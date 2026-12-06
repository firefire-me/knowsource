"""KnowSource RuntimeManager：真实 LangGraph 调度、HITL、预算和恢复。"""
from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt

from ..pipeline.rag import REJECT_TEMPLATE
from .config import DEFAULT_BUDGET, TERMINAL_RUN_STATUSES
from .agent_tools import SUBAGENT_REGISTRY, build_subagent_tools
from .graphs import (
    RuntimeGraphState,
    build_child_agent_graph,
    build_runtime_graph,
    graph_config,
    runtime_info,
)
from .models import RuntimeRepositoryError, fingerprint, sanitize_json
from .planners import LLMPlanner, RulePlanner, approval_input_hash, stable_call_key
from .repository import Repository
from .scenarios import capabilities_scenarios, get_scenario


class BudgetExhausted(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class RuntimeManagerConfig:
    owner: str = field(default_factory=lambda: f"runtime_{uuid4().hex[:12]}")
    lease_ttl_seconds: int = 30
    approval_ttl_seconds: int = 1800
    browser_base_url: str | None = None
    llm_config: Any | None = None
    checkpointer: Any | None = None
    auto_schedule: bool = True
    graph_timeout_seconds: float | None = None
    expense_lookup: Any | None = None


def _config_from_any(config: Any | None) -> RuntimeManagerConfig:
    if isinstance(config, RuntimeManagerConfig):
        return config
    if config is None:
        return RuntimeManagerConfig()
    data = dict(config) if isinstance(config, dict) else dict(getattr(config, "__dict__", {}))
    allowed = set(RuntimeManagerConfig.__dataclass_fields__)
    return RuntimeManagerConfig(**{key: value for key, value in data.items() if key in allowed})


class RuntimeManager:
    """运行引擎入口。

    Signature:
        RuntimeManager(repository, pipeline, gateway, artifact_store, config=None)
        async start()/close()/submit(request)->Run
        async pause/resume/cancel/decide/reconcile
        get_detail(run_id)->Run + evidence/tool_calls/approvals/checkpoints/browser_sessions
    """

    def __init__(self, repository: Repository, pipeline: Any = None, gateway: Any = None, artifact_store: Any = None, config: Any = None) -> None:
        self.repository = repository
        self.pipeline = pipeline
        self.gateway = gateway
        self.artifact_store = artifact_store
        self.config = _config_from_any(config)
        self.rule_planner = RulePlanner()
        self.llm_planner = LLMPlanner(self.config.llm_config)
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._resume_inputs: dict[str, Command] = {}
        self._started = False
        self._closing = False
        self._checkpointer = self.config.checkpointer
        self._saver_cm: Any = None
        self._graph: Any = None
        self._child_graph: Any = None
        self._subagent_tools: dict[str, Any] = {}
        self._checkpoint_db_path: Path | None = None
        self._recovery_task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        await self._ensure_graphs()
        await self._recover_expired_workers()
        self._recovery_task = asyncio.create_task(self._recovery_loop())

    async def _recovery_loop(self) -> None:
        while not self._closing:
            await asyncio.sleep(max(.2, min(2, self.config.lease_ttl_seconds / 3)))
            await self._recover_expired_workers()

    async def _recover_expired_workers(self) -> None:
        for run in self.repository.recover_interrupted():
            run_id = run["run_id"]
            for call in self.repository.list_tool_calls(run_id):
                if call["status"] == "pending" and self._is_browser_submission(call["tool_name"], call["arguments"]):
                    self.repository.finish_tool_call(call["call_key"], {
                        "status": "unknown_effect", "output": {"submission_key": self._extract_submission_key(call)},
                        "error": {"code": "UNKNOWN_EFFECT", "message": "worker interrupted during submission"},
                        "evidence": [], "artifact_ids": []})
            if hasattr(self.gateway, "recover_python"):
                try:
                    await self.gateway.recover_python(run_id)
                except Exception as exc:
                    self.repository.append_event(run_id, "cleanup_error", {"message": str(exc)})
                    for call in self.repository.list_tool_calls(run_id):
                        if call["status"] == "pending" and call["tool_name"] == "python_execute":
                            self.repository.finish_tool_call(call["call_key"], {
                                "status": "failed", "output": {}, "evidence": [], "artifact_ids": [],
                                "error": {"code": "CLEANUP_FAILED", "message": str(exc)}})
            self.repository.append_event(run_id, "run_interrupted", {"reason": "expired_worker_recovery"})

    async def close(self) -> None:
        self._closing = True
        if self._recovery_task:
            self._recovery_task.cancel()
            await asyncio.gather(self._recovery_task, return_exceptions=True)
        for run_id, task in list(self._tasks.items()):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            try:
                run = self.repository.get_run(run_id)
                if run["status"] not in TERMINAL_RUN_STATUSES and run["status"] != "waiting_input":
                    self.repository.update_run(run_id, {"status": "interrupted", "error": {"code": "RUNTIME_CLOSED", "message": "Runtime manager closed"}})
                    self.repository.append_event(run_id, "run_interrupted", {"reason": "manager_close"})
                self.repository.release_lease(run_id, self.config.owner)
            except RuntimeRepositoryError:
                pass
        self._tasks.clear()
        if self.gateway is not None and hasattr(self.gateway, "close"):
            result = self.gateway.close()
            if inspect.isawaitable(result):
                await result
        if self._saver_cm is not None:
            await self._saver_cm.__aexit__(None, None, None)
            self._saver_cm = None

    async def submit(self, request: dict[str, Any]) -> dict[str, Any]:
        if not request.get("plan") and self.artifact_store is not None:
            from ..demo.task_inputs import prepare_demo_request
            request = prepare_demo_request(request, self.artifact_store)
        scenario = get_scenario(request.get("scenario_id"))
        merged = dict(request)
        if scenario:
            merged.setdefault("goal", scenario["goal"])
            merged.setdefault("preset", scenario["preset"])
            merged.setdefault("planner_mode", scenario.get("planner_mode", "demo"))
            merged.setdefault("source_mode", scenario.get("source_mode", "replay"))
            budget = dict(scenario.get("budget") or {})
            budget.update(merged.get("budget") or merged.get("budgets") or {})
            if budget:
                merged["budget"] = budget
        run = self.repository.create_run(merged)
        if self.config.auto_schedule and run["status"] in {"queued", "interrupted"}:
            await self._schedule(run["run_id"])
        return self.repository.get_run(run["run_id"])

    async def pause(self, run_id: str) -> dict[str, Any]:
        run = self.repository.get_run(run_id)
        if run["status"] in TERMINAL_RUN_STATUSES:
            return run
        task = self._tasks.get(run_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        latest = self.repository.get_run(run_id)
        if latest["status"] not in TERMINAL_RUN_STATUSES and latest["status"] != "waiting_input":
            latest = self.repository.update_run(run_id, {"status": "paused", "error": None}, expected_version=latest["version"])
        self.repository.release_lease(run_id, self.config.owner)
        self.repository.append_event(run_id, "run_paused", {"reason": "user_pause"})
        return latest

    async def resume(self, run_id: str) -> dict[str, Any]:
        run = self.repository.get_run(run_id)
        self._ensure_resume_allowed(run_id)
        if run["status"] in TERMINAL_RUN_STATUSES or run["status"] == "running":
            return run
        if await self._restore_browser_after_restart(run_id):
            self._resume_inputs.pop(run_id, None)
        run = self.repository.get_run(run_id)
        if run["status"] != "queued":
            self.repository.append_event(run_id, "run_resumed", {"from_status": run["status"]})
            self.repository.update_run(run_id, {"status": "queued", "error": None}, expected_version=run["version"])
        await self._schedule(run_id)
        return self.repository.get_run(run_id)

    async def _restore_browser_after_restart(self, run_id: str) -> bool:
        browser = getattr(self.gateway, "browser", None)
        if browser is None:
            return False
        restored = False
        for session in self.repository.list_browser_sessions(run_id):
            info = await browser.sessioninfo(session["session_id"])
            if info.get("status") != "missing":
                continue
            restored = True
            result = await browser.restore_session(session["session_id"], session["url"],
                                                   {"run_id": run_id, "browser_base_url": self.config.browser_base_url})
            if result.get("status") != "needs_observe":
                raise RuntimeRepositoryError("BROWSER_RESTORE_FAILED", str(result), 503, run_id=run_id)
            # Page values and target observations do not survive a process restart.
            # Re-observe and re-approve fills; a confirmed submit is never repeated.
            plan = self._plan(run_id)
            submitted = any(s.get("status") == "completed" and
                            self._is_browser_submission(s.get("tool"), s.get("args", {})) for s in plan)
            if not submitted:
                for step in plan:
                    if step.get("tool") in {"browser_fill", "browser_observe"}:
                        step["status"] = "pending"
                self.repository.update_run(run_id, {"plan": plan})
            self._sync_browser_sessions_from_gateway(run_id)
        return restored

    async def cancel(self, run_id: str) -> dict[str, Any]:
        run = self.repository.get_run(run_id)
        if run["status"] in TERMINAL_RUN_STATUSES:
            return run
        if run["status"] != "cancelling":
            self.repository.update_run(run_id, {"status": "cancelling"}, expected_version=run["version"])
        task = self._tasks.get(run_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        for call in self.repository.list_tool_calls(run_id):
            if call["tool_name"] == "python_execute" and call["status"] == "pending" and hasattr(self.gateway, "cancel_python"):
                try:
                    await self.gateway.cancel_python(call["call_key"])
                except Exception as exc:
                    self.repository.append_event(run_id, "cleanup_error", {"call_key": call["call_key"], "message": str(exc)})
        cleanup_failure = next((c for c in self.repository.list_tool_calls(run_id)
                                if ((c.get("result") or {}).get("error") or {}).get("code") == "CLEANUP_FAILED"),
                               None)
        updated = self.repository.update_run(run_id, {
            "status": "failed" if cleanup_failure else "cancelled",
            "error": (cleanup_failure["result"]["error"] if cleanup_failure else None)})
        self.repository.release_lease(run_id, self.config.owner)
        self.repository.append_event(run_id, "run_finished", {"status": updated["status"]})
        return updated

    async def decide(self, approval_id: str, decision: str, expected_version: int, edited_input: dict[str, Any] | None = None, note: str | None = None) -> dict[str, Any]:
        approval = self.repository.decide_approval(approval_id, decision, expected_version, edited_input=edited_input, note=note)
        run = self.repository.get_run(approval["run_id"])
        if run["status"] in TERMINAL_RUN_STATUSES:
            return approval
        if decision == "edit":
            new_plan = self._apply_approval_edit(run.get("plan") or [], approval, edited_input or {})
            updated = self.repository.update_run(
                approval["run_id"],
                {"plan_revision": run["plan_revision"] + 1, "plan": new_plan, "status": "waiting_input"},
                expected_version=run["version"],
            )
            self.repository.append_event(approval["run_id"], "plan_updated", {"reason": "approval_edit", "approval_id": approval_id, "plan_revision": updated["plan_revision"]})
            edited_step = next((step for step in new_plan if step.get("id") == approval["step_id"]), None)
            if edited_step is not None:
                args = self._resolve_args(approval["run_id"], dict(edited_step.get("args") or {}))
                input_hash = self._approval_hash(edited_step["tool"], args)
                expires_at = (datetime.now(timezone.utc) + timedelta(seconds=self.config.approval_ttl_seconds)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
                self.repository.create_approval(approval["run_id"], edited_step["id"], edited_step["tool"], args, updated["plan_revision"], input_hash, expires_at)
            return approval
        if decision == "reject":
            draft = self._draft_result(approval["run_id"], summary_prefix="审批被拒绝，未执行副作用。")
            self.repository.update_run(approval["run_id"], {"status": "failed", "result": draft, "error": {"code": "APPROVAL_REJECTED", "message": note or "approval rejected"}})
            self.repository.append_event(approval["run_id"], "run_finished", {"status": "failed", "reason": "approval_rejected"})
            return approval
        if decision == "approve":
            current_task = self._tasks.get(approval["run_id"])
            if current_task and not current_task.done():
                if run["status"] != "waiting_input":
                    return approval
                # The HTTP decision can arrive before interrupt checkpointing
                # finishes. Await that task, then resume its saved interrupt.
                await asyncio.shield(current_task)
            self._resume_inputs[approval["run_id"]] = Command(resume={"approval_id": approval_id, "decision": decision})
            await self.resume(approval["run_id"])
        return approval

    async def reconcile(self, run_id: str, call_key: str, resolution: str) -> dict[str, Any]:
        call = self.repository.get_tool_call(call_key)
        if call["run_id"] != run_id:
            raise RuntimeRepositoryError("TOOL_CALL_RUN_MISMATCH", "ToolCall 不属于该 run", 409, run_id=run_id)
        if call["status"] != "unknown_effect":
            raise RuntimeRepositoryError("TOOL_CALL_NOT_UNKNOWN", "只有 unknown_effect 调用可 reconcile", 409, run_id=run_id)
        submission_key = self._extract_submission_key(call)
        lookup = self.config.expense_lookup
        if lookup is None:
            raise RuntimeRepositoryError("DEPENDENCY_UNAVAILABLE", "reconcile requires config.expense_lookup readback", 503, run_id=run_id)
        readback = lookup(submission_key) if not inspect.iscoroutinefunction(lookup) else await lookup(submission_key)
        if resolution in {"confirmed", "record_success"}:
            if not readback or readback.get("submission_key") != submission_key or not readback.get("expense_id"):
                raise RuntimeRepositoryError("RECONCILE_READBACK_MISMATCH", "未回读到匹配 submission_key 的外部记录", 409, run_id=run_id)
            status = "succeeded"
        elif resolution in {"not_applied", "allow_retry"}:
            if readback is not None:
                raise RuntimeRepositoryError("RECONCILE_RECORD_EXISTS", "外部记录已存在，禁止重试", 409, run_id=run_id)
            status = "failed"
        elif resolution in {"manual_review", "abandon"}:
            status = "blocked"
        else:
            raise RuntimeRepositoryError("INVALID_RECONCILE_RESOLUTION", "resolution 非法", 422, run_id=run_id)
        self.repository.resolve_tool_call(
            call_key,
            status,
            {"status": status, "output": {"reconcile_resolution": resolution, "readback": sanitize_json(readback)}, "evidence": [], "artifact_ids": []},
        )
        if call.get("step_id") and status != "blocked":
            self._set_step_status(run_id, call["step_id"], "completed" if status == "succeeded" else "pending")
            current = self.repository.get_run(run_id)
            if current["status"] != "cancelled":
                self.repository.update_run(run_id, {"status": "paused", "error": None})
        return self.get_detail(run_id)

    def get_detail(self, run_id: str) -> dict[str, Any]:
        self._sync_browser_sessions_from_gateway(run_id)
        run = self.repository.get_run(run_id)
        detail = dict(run)
        detail["evidence"] = self.repository.list_evidence(run_id)
        detail["tool_calls"] = self.repository.list_tool_calls(run_id)
        detail["approvals"] = self.repository.list_approvals(run_id)
        detail["checkpoints"] = self.repository.list_checkpoints(run_id)
        detail["browser_sessions"] = self.repository.list_browser_sessions(run_id)
        detail["reconciliation_required"] = any(call["status"] == "unknown_effect" for call in detail["tool_calls"])
        detail["graph_runtime"] = runtime_info(self._checkpointer, str(self._checkpoint_db_path) if self._checkpoint_db_path else None).__dict__
        return detail

    def capabilities(self) -> dict[str, Any]:
        tools = self.gateway.capabilities() if self.gateway is not None and hasattr(self.gateway, "capabilities") else []
        return {
            "tools": tools,
            "planner": {"demo": True, "llm": bool(getattr(getattr(self.config.llm_config, "chat", None), "enabled", False))},
            "presets": ["workflow", "react", "plan_execute", "multi_agent"],
            "scenarios": capabilities_scenarios(),
            "budgets": DEFAULT_BUDGET,
            "browser_base_url": self.config.browser_base_url,
            "graph_runtime": runtime_info(self._checkpointer, str(self._checkpoint_db_path) if self._checkpoint_db_path else None).__dict__,
        }

    async def _ensure_graphs(self) -> None:
        if self._checkpointer is None:
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

            self._checkpoint_db_path = self.repository.root_dir / "langgraph.db"
            self._saver_cm = AsyncSqliteSaver.from_conn_string(str(self._checkpoint_db_path))
            self._checkpointer = await self._saver_cm.__aenter__()
            await self._checkpointer.setup()
        self._graph = build_runtime_graph(self, self._checkpointer)
        self._child_graph = build_child_agent_graph(self, self._checkpointer)
        # subagent handoff 工具注册表（agent-as-tool），与图节点一一对应
        self._subagent_tools = build_subagent_tools(self)

    async def _schedule(self, run_id: str) -> None:
        if self._closing:
            return
        await self._ensure_graphs()
        existing = self._tasks.get(run_id)
        if existing and not existing.done():
            run = self.repository.get_run(run_id)
            if run["status"] == "running":
                return
            if existing is not asyncio.current_task():
                await asyncio.shield(existing)
        if self.repository.get_run(run_id)["status"] in TERMINAL_RUN_STATUSES:
            return
        self._tasks[run_id] = asyncio.create_task(self._run_guarded(run_id))
        await asyncio.sleep(0)

    def _lock_for(self, run_id: str) -> asyncio.Lock:
        if run_id not in self._locks:
            self._locks[run_id] = asyncio.Lock()
        return self._locks[run_id]

    async def _run_guarded(self, run_id: str) -> None:
        async with self._lock_for(run_id):
            if not self.repository.acquire_lease(run_id, self.config.owner, self.config.lease_ttl_seconds):
                self.repository.append_event(run_id, "run_lease_blocked", {"owner": self.config.owner})
                return
            heartbeat = asyncio.create_task(self._lease_heartbeat(run_id))
            started = time.monotonic()
            try:
                run = self.repository.get_run(run_id)
                if run["status"] not in {"queued", "paused", "interrupted", "waiting_input"}:
                    return
                if run["status"] != "running":
                    run = self.repository.update_run(run_id, {"status": "running", "error": None}, expected_version=run["version"])
                input_value: Any = self._resume_inputs.pop(run_id, None) or {
                    "run_id": run_id, "preset": run["preset"], "phase": "start",
                    "loop_count": 0, "failed": False, "done": False, "error": None}
                config = graph_config(run, "main")
                timeout = self._remaining_active_timeout(run)
                coro = self._graph.ainvoke(input_value, config, durability="sync")
                result = await asyncio.wait_for(coro, timeout=timeout) if timeout else await coro
                await self._sync_checkpoints(run_id, "main")
                if isinstance(result, dict) and "__interrupt__" in result:
                    return
            except BudgetExhausted as exc:
                self.repository.append_event(run_id, "budget_exhausted", {"reason": exc.reason})
                run = self.repository.get_run(run_id)
                if run["status"] not in TERMINAL_RUN_STATUSES:
                    self.repository.update_run(run_id, {"status": "failed", "error": {"code": "BUDGET_EXHAUSTED", "message": exc.reason}})
            except asyncio.TimeoutError:
                self.repository.append_event(run_id, "budget_exhausted", {"reason": "max_active_seconds exceeded"})
                run = self.repository.get_run(run_id)
                if run["status"] not in TERMINAL_RUN_STATUSES:
                    self.repository.update_run(run_id, {"status": "failed", "error": {"code": "BUDGET_EXHAUSTED", "message": "max_active_seconds exceeded"}})
            except asyncio.CancelledError:
                raise
            except RuntimeRepositoryError as exc:
                run = self.repository.get_run(run_id)
                if run["status"] not in TERMINAL_RUN_STATUSES and run["status"] != "waiting_input":
                    self.repository.update_run(run_id, {"status": "failed", "error": exc.to_dict()})
                self.repository.append_event(run_id, "run_error", exc.to_dict())
            except Exception as exc:
                run = self.repository.get_run(run_id)
                if run["status"] not in TERMINAL_RUN_STATUSES and run["status"] != "waiting_input":
                    self.repository.update_run(run_id, {"status": "failed", "error": {"code": "RUNTIME_ERROR", "message": str(exc)}})
                self.repository.append_event(run_id, "run_error", {"code": "RUNTIME_ERROR", "message": str(exc)})
            finally:
                heartbeat.cancel()
                try:
                    await heartbeat
                except asyncio.CancelledError:
                    pass
                self._add_active_seconds(run_id, max(0.0, time.monotonic() - started))
                self.repository.release_lease(run_id, self.config.owner)

    async def _lease_heartbeat(self, run_id: str) -> None:
        interval = max(0.2, self.config.lease_ttl_seconds / 3)
        while True:
            await asyncio.sleep(interval)
            if not self.repository.renew_lease(run_id, self.config.owner, self.config.lease_ttl_seconds):
                self.repository.append_event(run_id, "run_lease_lost", {"owner": self.config.owner})
                task = self._tasks.get(run_id)
                if task:
                    task.cancel()
                return

    async def graph_planning_node(self, state: RuntimeGraphState) -> RuntimeGraphState:
        run_id = state["run_id"]
        run = self.repository.get_run(run_id)
        plan = run.get("plan") or []
        if isinstance(plan, dict) and "steps" in plan:
            plan = plan["steps"]
        if not plan:
            if run.get("planner_mode") == "llm" and run["preset"] != "workflow":
                self._reserve_model_budget(run_id)
                tools = self._capabilities_for_planner()
                if run["preset"] == "multi_agent":
                    tools = [tool for tool in tools if tool["name"] in {"local_search", "web_search"}]
                try:
                    plan = await self.llm_planner.plan(run, tools)
                finally:
                    self._consume_model_usage(run_id, run)
            else:
                plan = self.rule_planner.plan(run)
            self._validate_plan(plan, run_id)
            latest = self.repository.get_run(run_id)
            updated = self.repository.update_run(run_id, {"plan": plan, "plan_revision": latest["plan_revision"] + 1}, expected_version=latest["version"])
            self.repository.append_event(run_id, "plan_updated", {"planner": "fixed_workflow" if run["preset"] == "workflow" else run.get("planner_mode"), "rule_label": self.rule_planner.label if run.get("planner_mode") != "llm" or run["preset"] == "workflow" else None, "plan_revision": updated["plan_revision"], "step_count": len(plan)})
        else:
            self._validate_plan(plan, run_id)
        return {"phase": "planned", "loop_count": state.get("loop_count", 0)}

    async def graph_deciding_node(self, state: RuntimeGraphState) -> RuntimeGraphState:
        run_id = state["run_id"]
        run = self.repository.get_run(run_id)
        if state.get("failed"):
            return {"done": True, "phase": "tool_failed"}
        if run["preset"] == "multi_agent":
            # supervisor 以 tool_call 形式下发 handoff 计划：首次进入按工具
            # 注册表为每个 subagent 生成一条同构调用，由条件边原生并行扇出；
            # agent_join 回流后直接收工，不再重复派发。
            if state.get("multi_agent_done"):
                return {"done": True, "phase": "multi_agent_merged",
                        "decision_summary": "parent merged child agent evidence"}
            return {
                "done": False,
                "phase": "multi_agent_dispatch",
                "agent_tool_calls": self._plan_subagent_calls(run_id),
            }
        next_step = await self._next_step_for_run(run_id)
        if next_step is None:
            return {"done": True, "phase": "ready_to_synthesize"}
        return {"done": False, "next_step_id": next_step["id"], "phase": "tool_selected", "decision_summary": next_step.get("summary", "")}

    async def graph_tool_node(self, state: RuntimeGraphState) -> RuntimeGraphState:
        run_id = state["run_id"]
        step_id = state.get("next_step_id")
        if not step_id:
            return {"done": True, "phase": "no_step"}
        step = self._step_by_id(run_id, step_id)
        before = len(self.repository.list_evidence(run_id))
        result = await self._execute_step(run_id, step)
        after = len(self.repository.list_evidence(run_id))
        if result.get("status") != "succeeded":
            return {"done": True, "failed": True, "error": result.get("error"), "phase": "tool_blocked"}
        run = self.repository.get_run(run_id)
        if run["preset"] == "react" and after <= before and step.get("tool") == "web_search":
            self.repository.append_event(run_id, "react_stopped", {"reason": "no_new_evidence_or_duplicate_query"})
            return {"done": True, "phase": "react_no_new_evidence"}
        return {"done": False, "phase": "tool_completed", "loop_count": state.get("loop_count", 0) + 1}

    async def graph_synthesize_node(self, state: RuntimeGraphState) -> RuntimeGraphState:
        run_id = state["run_id"]
        run = self.repository.get_run(run_id)
        if run["status"] != "running":
            return {"phase": "synth_skipped"}
        await self._sync_checkpoints(run_id, "main")
        if any(call["status"] == "unknown_effect" for call in self.repository.list_tool_calls(run_id)):
            self.repository.update_run(run_id, {"status": "interrupted", "result": self._draft_result(run_id),
                "error": {"code": "RECONCILIATION_REQUIRED", "message": "提交结果不明，请先回读核对"}})
            self.repository.append_event(run_id, "run_interrupted", {"reason": "unknown_effect"})
            return {"phase": "reconciliation_required"}
        if state.get("failed"):
            draft = self._draft_result(run_id, summary_prefix="运行被工具失败或审批阻断，以下为已取得证据草稿。")
            self.repository.update_run(run_id, {"status": "failed", "result": draft, "error": state.get("error") or {"code": "STEP_FAILED", "message": "step failed"}}, expected_version=run["version"])
            self.repository.append_event(run_id, "run_finished", {"status": "failed"})
            return {"phase": "failed"}
        result = await self._build_result(run_id)
        run = self.repository.get_run(run_id)
        self.repository.update_run(run_id, {"status": "completed", "result": result, "error": None}, expected_version=run["version"])
        self.repository.append_event(run_id, "run_finished", {"status": "completed"})
        return {"phase": "completed"}

    async def child_decide_node(self, state: RuntimeGraphState) -> RuntimeGraphState:
        run_id = state["run_id"]
        agent_id = state.get("agent_id") or "agent"
        allowed = set(state.get("allowed_tools") or [])
        if state.get("failed"):
            return {"done": True}
        for step in self._plan(run_id):
            if step.get("agent_id") == agent_id and step.get("tool") in allowed and step.get("status") not in {"completed", "blocked"}:
                completed = {s["id"] for s in self._plan(run_id) if s.get("status") == "completed"}
                if all(dep in completed for dep in step.get("depends_on") or []):
                    return {"done": False, "next_step_id": step["id"], "agent_id": agent_id, "allowed_tools": list(allowed), "phase": "child_tool_selected"}
        run = self.repository.get_run(run_id)
        evidence = [ev for ev in self.repository.list_evidence(run_id)
                    if (ev.get("metadata") or {}).get("agent_id") == agent_id]
        step_ids = {s["id"] for s in self._plan(run_id) if s.get("agent_id") == agent_id}
        calls = [c for c in self.repository.list_tool_calls(run_id) if c.get("step_id") in step_ids]
        next_step = None
        if run["planner_mode"] == "llm":
            self._reserve_model_budget(run_id)
            tools = [t for t in self._capabilities_for_planner() if t["name"] in allowed]
            try:
                next_step = await self.llm_planner.decide(run, tools, evidence, calls)
            finally:
                self._consume_model_usage(run_id, run)
        elif len(calls) < 2 and any(token in run["goal"] for token in ("交通", "高铁", "机场", "冲突")):
            if agent_id == "local_agent":
                next_step = {"tool": "local_search",
                             "args": {"question": "城际交通 高铁二等座 乘机条件 市内交通", "mode": "hybrid"},
                             "summary": "根据本地观察补查交通方式与审批边界"}
            elif evidence:
                next_step = {"tool": "web_search",
                             "args": {"query": "杭州机场交通票价和适用日期", "max_results": 5},
                             "summary": "外部观察缺少适用日期和精确票价，补查口径"}
        if next_step and next_step["tool"] in allowed:
            next_step = {**next_step, "id": f"{agent_id}_decision_{len(calls) + 1}",
                         "agent_id": agent_id, "status": "pending"}
            if self._is_duplicate_tool_query(run_id, next_step):
                next_step = None
            else:
                latest = self.repository.get_run(run_id)
                self.repository.update_run(run_id,
                    {"plan": [*self._plan(run_id), next_step],
                     "plan_revision": latest["plan_revision"] + 1}, expected_version=latest["version"])
        self.repository.append_event(run_id, "agent_decision", {
            "planner": run["planner_mode"], "private_evidence_ids": [ev["evidence_id"] for ev in evidence],
            "action": next_step["tool"] if next_step else "finish",
        }, agent_id=agent_id)
        if next_step:
            return {"done": False, "next_step_id": next_step["id"], "phase": "child_tool_selected"}
        return {"done": True, "agent_id": agent_id, "allowed_tools": list(allowed), "phase": "child_done"}

    async def child_tool_node(self, state: RuntimeGraphState) -> RuntimeGraphState:
        run_id = state["run_id"]
        step = self._step_by_id(run_id, state["next_step_id"])
        result = await self._execute_step(run_id, step)
        private = list(state.get("private_evidence_ids") or [])
        private.extend(ev["evidence_id"] for ev in self.repository.list_evidence(run_id)
                       if ev["evidence_id"] not in private
                       and (ev.get("metadata") or {}).get("agent_id") == state.get("agent_id"))
        return {"done": result.get("status") != "succeeded", "failed": result.get("status") != "succeeded",
                "error": result.get("error"), "agent_id": state.get("agent_id"),
                "allowed_tools": state.get("allowed_tools", []), "private_evidence_ids": private,
                "phase": "child_tool_done"}

    async def child_finish_node(self, state: RuntimeGraphState) -> RuntimeGraphState:
        return {"phase": "child_finished", "done": True, "agent_id": state.get("agent_id"), "private_evidence_ids": state.get("private_evidence_ids", [])}

    def _plan_subagent_calls(self, run_id: str) -> list[dict[str, Any]]:
        """supervisor 的 handoff 决策：为每个注册 subagent 产出一条工具调用。

        离线规则计划与在线 LLM 计划都已把步骤归属到 agent_id，这里按归属
        归并出工具入参 task，形成与 LLM function-calling 同构的
        ``{"name", "args"}`` 结构；执行事实仍以 plan/Repository 为准。
        """
        run = self.repository.get_run(run_id)
        plan = self._plan(run_id)
        calls: list[dict[str, Any]] = []
        for spec in SUBAGENT_REGISTRY:
            owned = [step for step in plan if step.get("agent_id") == spec["agent_id"]]
            summaries = [str(step.get("summary") or "").strip() for step in owned]
            task = "；".join(item for item in summaries if item) or run.get("goal", "")
            calls.append({
                "name": spec["tool_name"],
                "agent_id": spec["agent_id"],
                "args": {"task": task},
            })
        return calls

    def make_subagent_node(self, spec: dict[str, Any]):
        """生成主图中的 subagent 工具节点（图状态 ↔ handoff 工具适配器）。

        节点不再直接调用子图，而是从 supervisor 的 tool_call 计划取出本节点
        对应的调用参数，经 StructuredTool 注册表执行；框架注入的
        RunnableConfig 透传给工具，子图据此在同一 thread_id 下以节点名
        自动开辟嵌套 checkpoint namespace。
        """

        agent_id = spec["agent_id"]
        tool_name = spec["tool_name"]

        async def subagent_node(state: RuntimeGraphState, config: RunnableConfig) -> RuntimeGraphState:
            tool_call = next(
                item for item in state.get("agent_tool_calls", []) if item["agent_id"] == agent_id
            )
            tool_config = {
                **config,
                "configurable": {**config.get("configurable", {}), "run_id": state["run_id"]},
            }
            raw = await self._subagent_tools[tool_name].ainvoke(tool_call["args"], tool_config)
            outcome = json.loads(raw) if isinstance(raw, str) else raw
            # 只回传 add-reducer 通道，避免并行分支争抢父图同名 key。
            return {"agent_outcomes": [outcome]}

        return subagent_node

    async def invoke_subagent(
        self,
        *,
        agent_id: str,
        allowed_tools: list[str],
        task: str,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        """handoff 工具统一执行入口：生命周期事件、子图驱动与 checkpoint 归档。

        子图本身（build_child_agent_graph）只承载 decide/tool/finish 控制流；
        无论规则主管还是 LLM 主管发起，工具调用都收敛到这里，保证事件与
        归档逻辑只有一份。task 仅表达主管意图，不作为第二份执行事实。
        """
        run_id = config["configurable"]["run_id"]
        self.repository.append_event(
            run_id,
            "agent_started",
            {"agent_id": agent_id, "allowed_tools": list(allowed_tools),
             "namespace": f"multi_agent/{agent_id}", "task": task},
            agent_id=agent_id,
        )
        child_input = {
            "run_id": run_id,
            "preset": "multi_agent",
            "agent_id": agent_id,
            "allowed_tools": list(allowed_tools),
            "loop_count": 0,
        }
        try:
            child_state = await self._child_graph.ainvoke(child_input, config, durability="sync")
        except Exception as exc:  # 子图意外异常不炸掉整条 run，交给 join 按失败收口
            failed = True
            error: dict[str, Any] | None = {
                "code": "SUBAGENT_ERROR", "message": str(exc), "retryable": False
            }
        else:
            failed = bool(child_state.get("failed"))
            error = child_state.get("error")
        await self._sync_checkpoints(run_id, f"multi_agent/{agent_id}", ns_prefix=f"{agent_id}:")
        self.repository.append_event(
            run_id,
            "agent_failed" if failed else "agent_finished",
            {"agent_id": agent_id},
            agent_id=agent_id,
        )
        return {"agent_id": agent_id, "failed": failed, "error": error}

    async def graph_agent_join_node(self, state: RuntimeGraphState) -> RuntimeGraphState:
        """fan-out barrier：两个 subagent 工具全部返回后才执行一次。"""
        outcomes = list(state.get("agent_outcomes") or [])
        failed_outcome = next((item for item in outcomes if item.get("failed")), None)
        self.repository.append_event(
            state["run_id"],
            "multi_agent_merged",
            {"policy": "preserve_conflicts", "agent_count": len(SUBAGENT_REGISTRY)},
        )
        update: RuntimeGraphState = {
            "multi_agent_done": True,
            "phase": "multi_agent_merged",
        }
        if failed_outcome is not None:
            update["failed"] = True
            update["error"] = failed_outcome.get("error") or {
                "code": "SUBAGENT_FAILED",
                "message": f"{failed_outcome.get('agent_id')} terminated with failure",
            }
        return update

    async def _next_step_for_run(self, run_id: str) -> dict[str, Any] | None:
        run = self.repository.get_run(run_id)
        plan = self._plan(run_id)
        completed = {step.get("id") for step in plan if step.get("status") == "completed"}
        for step in plan:
            if step.get("status") in {"completed", "blocked"}:
                continue
            if any(dep not in completed for dep in step.get("depends_on") or []):
                continue
            return step
        if run["preset"] == "react":
            if run.get("planner_mode") == "llm":
                self._reserve_model_budget(run_id)
                try:
                    candidate = await self.llm_planner.decide(run, self._capabilities_for_planner(), self.repository.list_evidence(run_id), self.repository.list_tool_calls(run_id))
                finally:
                    self._consume_model_usage(run_id, run)
            else:
                candidate = self.rule_planner.react_next(run, self.repository.list_evidence(run_id), self.repository.list_tool_calls(run_id))
            if candidate is not None:
                if self._is_duplicate_tool_query(run_id, candidate):
                    self.repository.append_event(run_id, "react_stopped", {"reason": "duplicate_query", "query": (candidate.get("args") or {}).get("query")})
                    return None
                latest = self.repository.get_run(run_id)
                new_plan = self._plan(run_id) + [candidate]
                self.repository.update_run(run_id, {"plan": new_plan, "plan_revision": latest["plan_revision"] + 1}, expected_version=latest["version"])
                self.repository.append_event(run_id, "plan_updated", {"decision_summary": candidate.get("summary"), "plan_revision": latest["plan_revision"] + 1})
                return candidate
        return None

    def _validate_plan(self, plan: Any, run_id: str) -> None:
        if not isinstance(plan, list) or not plan:
            raise RuntimeRepositoryError("INVALID_PLAN", "计划必须包含步骤", 422, run_id=run_id)
        ids = [step.get("id") for step in plan if isinstance(step, dict)]
        if len(ids) != len(plan) or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
            raise RuntimeRepositoryError("INVALID_PLAN", "计划步骤编号缺失或重复", 422, run_id=run_id)
        by_id = {step["id"]: step for step in plan}
        visiting, finished = set(), set()
        def visit(step_id: str):
            if step_id in visiting:
                raise RuntimeRepositoryError("INVALID_PLAN", "计划存在循环依赖", 422, run_id=run_id)
            if step_id in finished:
                return
            visiting.add(step_id)
            step = by_id[step_id]
            if not isinstance(step.get("args", {}), dict) or not isinstance(step.get("tool"), str):
                raise RuntimeRepositoryError("INVALID_PLAN", "工具步骤参数非法", 422, run_id=run_id)
            dependencies = step.get("depends_on") or []
            if not isinstance(dependencies, list) or any(d not in by_id for d in dependencies):
                raise RuntimeRepositoryError("INVALID_PLAN", "计划依赖不存在", 422, run_id=run_id)
            for dependency in dependencies:
                visit(dependency)
            visiting.remove(step_id)
            finished.add(step_id)
        for step_id in ids:
            visit(step_id)

    async def _execute_step(self, run_id: str, step: dict[str, Any]) -> dict[str, Any]:
        stored = self._step_by_id(run_id, step["id"])
        if stored.get("status") == "completed":
            return {"status": "succeeded", "output": {"reused_step": True}}
        self._set_step_status(run_id, step["id"], "running")
        result = await self._execute_tool(run_id, stored)
        final_status = "completed" if result.get("status") == "succeeded" else "blocked"
        self._set_step_status(run_id, step["id"], final_status)
        return result

    async def _execute_tool(self, run_id: str, step: dict[str, Any]) -> dict[str, Any]:
        if self.gateway is None:
            raise RuntimeRepositoryError("DEPENDENCY_UNAVAILABLE", "ToolGateway 未配置", 503, run_id=run_id)
        run = self.repository.get_run(run_id)
        tool_name = step["tool"]
        args = self._resolve_args(run_id, dict(step.get("args") or {}))
        effect_type = self._effect_type(tool_name, step)
        call_key = stable_call_key(run_id, run["plan_revision"], step["id"], tool_name, args)
        existing = self._get_tool_call_or_none(call_key)
        if existing and existing["status"] == "succeeded":
            self.repository.append_event(run_id, "tool_reused", {"call_key": call_key, "tool_name": tool_name}, step_id=step["id"], agent_id=step.get("agent_id"))
            return existing["result"] or {"status": "succeeded", "output": {"reused": True}}
        if existing and existing["status"] == "unknown_effect":
            raise RuntimeRepositoryError("RECONCILIATION_REQUIRED", "存在 unknown_effect 调用，需先 reconcile", 409, run_id=run_id)
        approved = False
        approval_hash = self._approval_hash(tool_name, args)
        if effect_type == "requires_approval":
            approval = self._matching_approval(run_id, step, tool_name, args, approval_hash)
            if approval is None:
                expires_at = (datetime.now(timezone.utc) + timedelta(seconds=self.config.approval_ttl_seconds)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
                approval = self.repository.create_approval(run_id, step["id"], tool_name, args, run["plan_revision"], approval_hash, expires_at)
                latest = self.repository.get_run(run_id)
                if latest["status"] != "waiting_input":
                    self.repository.update_run(run_id, {"status": "waiting_input"}, expected_version=latest["version"])
                self.repository.append_event(run_id, "run_paused", {"reason": "approval_required", "approval_id": approval["approval_id"]})
                interrupt({"type": "approval_required", "approval_id": approval["approval_id"], "run_id": run_id, "step_id": step["id"], "tool_name": tool_name, "arguments": args, "input_hash": approval_hash})
                return await self._execute_tool(run_id, self._step_by_id(run_id, step["id"]))
            if approval["status"] == "approved":
                approved = True
            elif approval["status"] in {"pending", "expired"}:
                latest = self.repository.get_run(run_id)
                if latest["status"] != "waiting_input":
                    self.repository.update_run(run_id, {"status": "waiting_input"}, expected_version=latest["version"])
                interrupt({"type": "approval_required", "approval_id": approval["approval_id"], "run_id": run_id, "step_id": step["id"], "tool_name": tool_name, "arguments": args, "input_hash": approval_hash})
                return await self._execute_tool(run_id, self._step_by_id(run_id, step["id"]))
            else:
                return {"status": "blocked", "output": {}, "evidence": [], "artifact_ids": [], "error": {"code": "APPROVAL_NOT_GRANTED", "message": approval["status"], "retryable": False}}
        if existing is None:
            self._reserve_tool_budget(run_id, tool_name)
            self.repository.begin_tool_call(call_key, run_id, step["id"], tool_name, args, effect_type)
        context = {
            "run_id": run_id,
            "step_id": step["id"],
            "call_key": call_key,
            "source_mode": run["source_mode"],
            "scenario_id": run.get("scenario_id"),
            "artifact_store": self.artifact_store,
            "browser_base_url": self.config.browser_base_url,
            "approved": approved,
            "approval_input_hash": approval_hash,
            "event_callback": lambda event_type, payload: self.repository.append_event(run_id, event_type, payload, step_id=step["id"], agent_id=step.get("agent_id")),
        }
        dispatched = False
        try:
            raw = self.gateway.execute(tool_name, args, context)
            dispatched = True
            result = await raw if inspect.isawaitable(raw) else raw
        except asyncio.CancelledError:
            if dispatched and self._is_browser_submission(tool_name, args):
                self.repository.finish_tool_call(call_key, {"status": "unknown_effect", "output": {"submission_key": self._extract_submission_key_from_args(args)}, "evidence": [], "artifact_ids": [], "error": {"code": "UNKNOWN_EFFECT", "message": "cancelled after browser submission dispatch", "retryable": False}})
            raise
        except Exception as exc:
            if dispatched and self._is_browser_submission(tool_name, args):
                result = {"status": "unknown_effect", "output": {"submission_key": self._extract_submission_key_from_args(args)}, "evidence": [], "artifact_ids": [], "error": {"code": "UNKNOWN_EFFECT", "message": str(exc), "retryable": False}}
            else:
                result = {"status": "failed", "output": {}, "evidence": [], "artifact_ids": [], "error": {"code": "TOOL_EXECUTION_ERROR", "message": str(exc), "retryable": False}}
        if self._is_browser_submission(tool_name, args):
            if (result.get("error") or {}).get("code") == "UNKNOWN_EFFECT":
                result["status"] = "unknown_effect"
            elif run.get("scenario_id") == "unknown-effect-reconcile" and result["status"] == "succeeded":
                result = {**result, "status": "unknown_effect",
                          "error": {"code": "UNKNOWN_EFFECT",
                                    "message": "受控故障：实际提交完成后丢弃回执", "retryable": False},
                          "output": {**result.get("output", {}), "simulated_receipt_loss": True}}
        for evidence in result.get("evidence") or []:
            evidence = dict(evidence)
            if step.get("agent_id"):
                evidence["metadata"] = {**(evidence.get("metadata") or {}),
                                        "agent_id": step["agent_id"]}
            self.repository.put_evidence(run_id, evidence)
        self._record_browser_session(run_id, result.get("output") or {})
        self.repository.finish_tool_call(call_key, result)
        return result

    def _effect_type(self, tool_name: str, step: dict[str, Any]) -> str:
        spec_effect = "read_only"
        try:
            spec_effect = self.gateway.spec(tool_name).get("effect_type", "read_only")
        except Exception:
            pass
        if spec_effect == "requires_approval":
            return spec_effect
        if step.get("effect_type") == "requires_approval":
            return "requires_approval"
        return spec_effect

    def _approval_hash(self, tool_name: str, args: dict[str, Any]) -> str:
        if tool_name == "python_execute" and hasattr(self.gateway, "approval_fingerprint"):
            return _canonical_hash(self.gateway.approval_fingerprint(tool_name, args))
        return approval_input_hash(tool_name, args)

    def _matching_approval(self, run_id: str, step: dict[str, Any], tool_name: str, args: dict[str, Any], input_hash: str) -> dict[str, Any] | None:
        revision = self.repository.get_run(run_id)["plan_revision"]
        for approval in reversed(self.repository.list_approvals(run_id)):
            if (approval["step_id"] == step["id"] and approval["tool_name"] == tool_name
                    and approval["input_hash"] == input_hash and approval["plan_revision"] == revision):
                if approval["status"] == "expired" or datetime.fromisoformat(
                        approval["expires_at"].replace("Z", "+00:00")) <= datetime.now(timezone.utc):
                    return None
                return approval
        return None

    def _reserve_tool_budget(self, run_id: str, tool_name: str) -> None:
        run = self.repository.get_run(run_id)
        budget = dict(run.get("budget") or {})
        used = dict(budget.get("used") or {})
        if used.get("tool_calls", 0) + 1 > budget.get("max_tool_calls", DEFAULT_BUDGET["max_tool_calls"]):
            raise BudgetExhausted("max_tool_calls exceeded")
        if tool_name == "web_search" and used.get("search_rounds", 0) + 1 > budget.get("max_search_rounds", DEFAULT_BUDGET["max_search_rounds"]):
            raise BudgetExhausted("max_search_rounds exceeded")
        used["tool_calls"] = used.get("tool_calls", 0) + 1
        if tool_name == "web_search":
            used["search_rounds"] = used.get("search_rounds", 0) + 1
        budget["used"] = used
        self.repository.update_run(run_id, {"budget": budget}, expected_version=run["version"])

    def _reserve_model_budget(self, run_id: str) -> None:
        run = self.repository.get_run(run_id)
        budget = dict(run.get("budget") or {})
        used = dict(budget.get("used") or {})
        if used.get("tokens", 0) >= budget.get("max_tokens", DEFAULT_BUDGET["max_tokens"]):
            raise BudgetExhausted("max_tokens exhausted before model call")
        if used.get("model_steps", 0) + 1 > budget.get("max_model_steps", DEFAULT_BUDGET["max_model_steps"]):
            raise BudgetExhausted("max_model_steps exceeded")
        used["model_steps"] = used.get("model_steps", 0) + 1
        budget["used"] = used
        self.repository.update_run(run_id, {"budget": budget}, expected_version=run["version"])

    def _consume_model_usage(self, run_id: str, planner_run: dict[str, Any]) -> None:
        usage = planner_run.pop("_planner_usage", None)
        if not isinstance(usage, dict):
            return
        count = usage.get("total_tokens")
        if not isinstance(count, (int, float)) or count < 0:
            return
        run = self.repository.get_run(run_id)
        budget = dict(run["budget"])
        used = dict(budget["used"])
        used["tokens"] = used.get("tokens", 0) + int(count)
        budget["used"] = used
        self.repository.update_run(run_id, {"budget": budget}, expected_version=run["version"])
        self.repository.append_event(run_id, "model_usage", usage)
        if used["tokens"] > budget["max_tokens"]:
            raise BudgetExhausted("max_tokens exceeded")

    def _add_active_seconds(self, run_id: str, seconds: float) -> None:
        try:
            run = self.repository.get_run(run_id)
            budget = dict(run.get("budget") or {})
            used = dict(budget.get("used") or {})
            used["active_seconds"] = round(float(used.get("active_seconds", 0.0)) + seconds, 3)
            budget["used"] = used
            self.repository.update_run(run_id, {"budget": budget}, expected_version=run["version"])
        except Exception:
            return

    def _remaining_active_timeout(self, run: dict[str, Any]) -> float | None:
        budget = run.get("budget") or {}
        limit = float(budget.get("max_active_seconds", DEFAULT_BUDGET["max_active_seconds"]))
        used = float((budget.get("used") or {}).get("active_seconds", 0.0))
        if limit <= used:
            raise BudgetExhausted("max_active_seconds exhausted before execution")
        return min(self.config.graph_timeout_seconds or limit, limit - used)

    async def _build_result(self, run_id: str) -> dict[str, Any]:
        run = self.repository.get_run(run_id)
        evidence = self.repository.list_evidence(run_id)
        trace = None
        answer_text = self._answer_from_evidence(evidence)
        calculation = None
        receipt = None
        for call in self.repository.list_tool_calls(run_id):
            if call["status"] != "succeeded":
                continue
            output = (call.get("result") or {}).get("output") or {}
            if call["tool_name"] == "python_execute":
                try:
                    calculation = json.loads(output.get("stdout", ""))
                except (TypeError, ValueError):
                    pass
            if call["tool_name"] == "browser_click":
                receipt = output.get("readback") or output
        if isinstance(calculation, dict) and calculation.get("amount_fen") is not None:
            answer_text = f"已从虚构行程 CSV 计算合规方案：{calculation.get('city', '')}，高铁二等座，{calculation['amount_fen'] / 100:.2f} 元。"
            if receipt and receipt.get("expense_id"):
                answer_text += f"\n本地差旅申请已提交并回读确认，申请编号：{receipt['expense_id']}。"
        elif evidence and run["planner_mode"] == "llm" and run["preset"] != "workflow":
            feedback = None
            for attempt in range(2):
                self._reserve_model_budget(run_id)
                model_run = self.repository.get_run(run_id)
                model_run["_synthesis_feedback"] = feedback
                try:
                    answer_text = await self.llm_planner.synthesize(model_run, evidence)
                    break
                except RuntimeRepositoryError as exc:
                    if exc.code not in {"UNSUPPORTED_CLAIMS", "SYNTHESIS_INVALID"} or attempt == 1:
                        raise
                    feedback = exc.message
                    self.repository.append_event(run_id, "synthesis_rejected", {
                        "error": exc.to_dict(), "action": "retry_with_validation_feedback"})
                finally:
                    self._consume_model_usage(run_id, model_run)
        if run["preset"] == "workflow" and self.pipeline is not None and hasattr(self.pipeline, "answer"):
            workflow_pipeline = self.pipeline
            model_run = None
            if run["planner_mode"] == "llm":
                from ..pipeline.rag import RAGPipeline
                if not getattr(getattr(self.config.llm_config, "chat", None), "enabled", False):
                    raise RuntimeRepositoryError("DEPENDENCY_UNAVAILABLE", "Workflow在线生成需要配置chat Key", 503, run_id=run_id)
                self._reserve_model_budget(run_id)
                model_run = self.repository.get_run(run_id)
                workflow_pipeline = RAGPipeline(self.pipeline.kb, self.pipeline.settings,
                                                llm_config=self.config.llm_config)
                primary = getattr(workflow_pipeline.generator, "primary", None)
                if primary:
                    primary.max_output_tokens = min(4096, model_run["budget"]["max_tokens"] -
                                                    model_run["budget"]["used"]["tokens"])
            try:
                answer = await asyncio.to_thread(workflow_pipeline.answer, run["goal"])
            finally:
                primary = getattr(getattr(workflow_pipeline, "generator", None), "primary", None)
                usage = getattr(primary, "last_usage", None)
                if model_run is not None and usage:
                    chat = self.config.llm_config.chat
                    model_run["_planner_usage"] = {**usage, "model": chat.model,
                                                    "provider": chat.provider, "operation": "workflow_generate"}
                    self._consume_model_usage(run_id, model_run)
            trace = answer.to_dict() if hasattr(answer, "to_dict") else sanitize_json(answer)
            answer_text = str(trace.get("answer") or trace.get("answer_text") or answer_text) if isinstance(trace, dict) else str(trace)
        artifacts = self._artifact_metadata_for_run(run_id)
        result = {"answer_text": answer_text, "citations": evidence, "artifacts": artifacts, "summary": f"已完成 {len(evidence)} 条证据、{len(artifacts)} 个产物。"}
        if trace is not None:
            result["trace"] = trace
        return result

    def _draft_result(self, run_id: str, summary_prefix: str = "运行已暂停，以下为已取得证据草稿。") -> dict[str, Any]:
        evidence = self.repository.list_evidence(run_id)
        artifacts = self._artifact_metadata_for_run(run_id)
        return {"answer_text": self._answer_from_evidence(evidence), "citations": evidence, "artifacts": artifacts, "summary": f"{summary_prefix} 已保留 {len(evidence)} 条证据。"}

    def _artifact_metadata_for_run(self, run_id: str) -> list[dict[str, Any]]:
        metas: list[dict[str, Any]] = []
        if self.artifact_store is None:
            return metas
        seen: set[str] = set()
        for call in self.repository.list_tool_calls(run_id):
            for artifact_id in (call.get("result") or {}).get("artifact_ids") or []:
                if artifact_id in seen:
                    continue
                seen.add(artifact_id)
                try:
                    metas.append(self.artifact_store.get(artifact_id))
                except Exception:
                    metas.append({"artifact_id": artifact_id, "missing": True})
        return metas

    def _answer_from_evidence(self, evidence: list[dict[str, Any]]) -> str:
        if not evidence:
            return REJECT_TEMPLATE
        lines = ["基于已取得证据的摘要："]
        for index, item in enumerate(evidence[:6], start=1):
            quote = str(item.get("quote") or "").strip().replace("\n", " ")[:180]
            lines.append(f"[{index}] {quote}")
        return "\n".join(lines)

    def _plan(self, run_id: str) -> list[dict[str, Any]]:
        plan = self.repository.get_run(run_id).get("plan") or []
        if isinstance(plan, dict) and "steps" in plan:
            plan = plan["steps"]
        return list(plan)

    def _step_by_id(self, run_id: str, step_id: str) -> dict[str, Any]:
        for step in self._plan(run_id):
            if step.get("id") == step_id:
                return dict(step)
        raise RuntimeRepositoryError("STEP_NOT_FOUND", f"Step 不存在: {step_id}", 404, run_id=run_id)

    def _set_step_status(self, run_id: str, step_id: str, status: str) -> None:
        run = self.repository.get_run(run_id)
        plan = self._plan(run_id)
        changed = False
        for step in plan:
            if step.get("id") == step_id and step.get("status") != status:
                step["status"] = status
                changed = True
        if changed:
            self.repository.update_run(run_id, {"plan": plan}, expected_version=run["version"])
            self.repository.append_event(run_id, "step_status_changed", {"step_id": step_id, "status": status})

    def _apply_approval_edit(self, plan: list[dict[str, Any]], approval: dict[str, Any], edited_input: dict[str, Any]) -> list[dict[str, Any]]:
        new_plan: list[dict[str, Any]] = []
        for step in plan:
            item = dict(step)
            if item.get("id") == approval["step_id"]:
                item["args"] = sanitize_json(edited_input or item.get("args") or {})
                item["status"] = "pending"
            new_plan.append(item)
        return new_plan

    def _get_tool_call_or_none(self, call_key: str) -> dict[str, Any] | None:
        try:
            return self.repository.get_tool_call(call_key)
        except RuntimeRepositoryError as exc:
            if exc.status_code == 404:
                return None
            raise

    def _resolve_args(self, run_id: str, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self._resolve_args(run_id, item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._resolve_args(run_id, item) for item in value]
        if value == "$latest_browser":
            sessions = self.repository.list_browser_sessions(run_id)
            return sessions[-1]["session_id"] if sessions else ""
        if value == "$observation":
            sessions = self.repository.list_browser_sessions(run_id)
            return sessions[-1].get("observation_id") if sessions else ""
        if value == "$submission_key":
            run = self.repository.get_run(run_id)
            return "sub_" + fingerprint({"run_id": run_id, "request_key": run.get("request_key")})[:24]
        if value == "$calculation_amount_yuan":
            return self._latest_calculation_amount_yuan(run_id)
        if value == "$input_artifacts":
            run = self.repository.get_run(run_id)
            return (run.get("plan") if isinstance(run.get("plan"), dict) else {}).get("input_artifact_ids", [])
        if isinstance(value, str) and value.startswith("/"):
            base = self.config.browser_base_url
            if base:
                return base.rstrip("/") + value
        return value

    def _latest_calculation_amount_yuan(self, run_id: str) -> str:
        for call in reversed(self.repository.list_tool_calls(run_id)):
            if call.get("tool_name") != "python_execute":
                continue
            output = (call.get("result") or {}).get("output") or {}
            if "amount_yuan" in output:
                return str(output["amount_yuan"])
            if "amount_fen" in output:
                return str(round(float(output["amount_fen"]) / 100, 2))
            stdout = output.get("stdout")
            if stdout:
                try:
                    data = json.loads(stdout)
                    if "amount_yuan" in data:
                        return str(data["amount_yuan"])
                    if "amount_fen" in data:
                        return str(round(float(data["amount_fen"]) / 100, 2))
                except Exception:
                    pass
        raise RuntimeRepositoryError("CALCULATION_RESULT_MISSING", "计算结果缺少可核验金额，不能填写申请", 409,
                                     run_id=run_id)

    def _is_duplicate_tool_query(self, run_id: str, step: dict[str, Any]) -> bool:
        if step.get("tool") != "web_search":
            return False
        query = (step.get("args") or {}).get("query")
        return any(call.get("tool_name") == "web_search" and (call.get("arguments") or {}).get("query") == query for call in self.repository.list_tool_calls(run_id))

    def _capabilities_for_planner(self) -> list[dict[str, Any]]:
        if self.gateway is None or not hasattr(self.gateway, "capabilities"):
            return []
        tools = []
        for capability in self.gateway.capabilities():
            if not capability.get("ready", True):
                continue
            spec = self.gateway.spec(capability["name"])
            tools.append({**capability, "input_schema": spec.get("input_schema") or {}})
        return tools

    def _record_browser_session(self, run_id: str, output: dict[str, Any]) -> None:
        session_id = output.get("session_id")
        if not session_id:
            return
        self.repository.upsert_browser_session(
            run_id,
            {
                "session_id": session_id,
                "control_state": output.get("state") or output.get("control_state") or "agent_control",
                "observation_id": output.get("observation_id"),
                "url": output.get("url"),
                "metadata": output,
            },
        )

    def _sync_browser_sessions_from_gateway(self, run_id: str) -> None:
        browser = getattr(self.gateway, "browser", None)
        sessions = getattr(browser, "_sessions", None)
        if not isinstance(sessions, dict):
            return
        for session_id, session in sessions.items():
            if getattr(session, "run_id", None) not in {None, run_id}:
                continue
            self.repository.upsert_browser_session(
                run_id,
                {
                    "session_id": session_id,
                    "control_state": getattr(session, "state", "agent_control"),
                    "observation_id": getattr(session, "observation_id", None),
                    "url": getattr(getattr(session, "page", None), "url", None),
                    "metadata": {"target_count": len(getattr(session, "targets", []) or [])},
                },
            )

    def _ensure_resume_allowed(self, run_id: str) -> None:
        if any(((call.get("result") or {}).get("error") or {}).get("code") == "CLEANUP_FAILED"
               for call in self.repository.list_tool_calls(run_id)):
            raise RuntimeRepositoryError("CLEANUP_REQUIRED", "工具资源清理未完成，请先核对运行环境", 409,
                                         run_id=run_id)
        if any(call["status"] == "unknown_effect" for call in self.repository.list_tool_calls(run_id)):
            raise RuntimeRepositoryError("RECONCILIATION_REQUIRED", "存在 unknown_effect 调用，需先 reconcile", 409, run_id=run_id)
        for session in self.repository.list_browser_sessions(run_id):
            if session.get("control_state") == "manual_control":
                raise RuntimeRepositoryError("BROWSER_MANUAL_CONTROL", "浏览器仍在 manual_control，需 continue 后重新 observe", 409, run_id=run_id)

    async def _sync_checkpoints(
        self,
        run_id: str,
        namespace: str,
        thread_id: str | None = None,
        ns_prefix: str | None = None,
    ) -> None:
        if self._checkpointer is None:
            return
        run = self.repository.get_run(run_id)
        target_thread = thread_id or str(run["thread_id"])
        cfg = {"configurable": {"thread_id": target_thread}}
        rows = [item async for item in self._checkpointer.alist(cfg, limit=50)]
        if not rows:
            rows = [
                item
                async for item in self._checkpointer.alist(None, limit=200)
                if item.config.get("configurable", {}).get("thread_id") == target_thread
            ]

        def _in_namespace(item: Any) -> bool:
            # 子图与主图共享 thread_id，区别只在节点名派生的嵌套
            # checkpoint_ns（如 local_agent:<uuid>）：主图归档空 ns，
            # 子图按前缀过滤，避免同一 checkpoint 串到错误的业务 namespace。
            ns = item.config.get("configurable", {}).get("checkpoint_ns", "")
            return (not ns) if ns_prefix is None else ns.startswith(ns_prefix)

        rows = [item for item in rows if _in_namespace(item)]
        for item in rows:
            checkpoint_id = item.config.get("configurable", {}).get("checkpoint_id")
            if checkpoint_id:
                checkpoint = item.checkpoint if isinstance(item.checkpoint, dict) else {}
                self.repository.record_checkpoint(run_id, namespace, checkpoint_id,
                    {"actual_created_at": checkpoint.get("ts"), "source": "langgraph_sqlite",
                     "thread_id": target_thread,
                     "checkpoint_ns": item.config.get("configurable", {}).get("checkpoint_ns", "")})

    def _extract_submission_key(self, call: dict[str, Any]) -> str:
        key = self._extract_submission_key_from_args(call.get("arguments") or {}) or ((call.get("result") or {}).get("output") or {}).get("submission_key")
        if key:
            return key
        for prior in reversed(self.repository.list_tool_calls(call["run_id"])):
            args = prior.get("arguments") or {}
            if prior["tool_name"] == "browser_fill" and (args.get("target") or {}).get("name") == "申请识别码":
                return str(args.get("value") or "")
        return self._resolve_args(call["run_id"], "$submission_key")

    def _extract_submission_key_from_args(self, args: Any) -> str:
        if isinstance(args, dict):
            if "submission_key" in args:
                return str(args["submission_key"])
            for value in args.values():
                found = self._extract_submission_key_from_args(value)
                if found:
                    return found
        if isinstance(args, list):
            for value in args:
                found = self._extract_submission_key_from_args(value)
                if found:
                    return found
        return ""

    def _is_browser_submission(self, tool_name: str, args: dict[str, Any]) -> bool:
        if tool_name != "browser_click":
            return False
        target = args.get("target") or {}
        name = str(target.get("name") or "")
        return "提交" in name or "submit" in name.lower()


def _canonical_hash(value: dict[str, Any]) -> str:
    raw = json.dumps(sanitize_json(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + sha256(raw).hexdigest()
