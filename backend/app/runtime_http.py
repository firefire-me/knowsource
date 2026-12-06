"""HTTP adapter: durable runs, resumable event stream and human decisions."""
from __future__ import annotations

import asyncio
import inspect
import json
import math
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal: str = Field(min_length=1, max_length=12000)
    preset: Literal["workflow", "react", "plan_execute", "multi_agent"] = "react"
    planner_mode: Literal["demo", "llm"] = "demo"
    source_mode: Literal["replay", "live"] = "replay"
    scenario_id: str | None = None
    request_key: str = Field(min_length=1, max_length=160)
    budget: dict[str, int | float] | None = None


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject", "edit"]
    expected_version: int = Field(ge=1)
    edited_input: dict[str, Any] | None = None
    note: str | None = Field(default=None, max_length=2000)


class ControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_version: int | None = None


class InputRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_id: str
    arguments: dict[str, Any]
    expected_version: int = Field(ge=1)


class ReconcileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    call_key: str
    resolution: Literal["confirmed", "not_applied", "manual_review"]


class BrowserControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str


async def _resolve(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def create_runtime_router(manager: Any, repository: Any, artifacts: Any,
                          gateway: Any, config: dict[str, Any]) -> APIRouter:
    router = APIRouter()

    @router.get("/api/capabilities")
    async def capabilities() -> dict:
        from .runtime.config import DEFAULT_BUDGET
        from .runtime.scenarios import SCENARIOS
        return {
            "tools": await asyncio.to_thread(gateway.capabilities),
            "planner": {"demo": True, "llm": bool(config.get("llm_enabled"))},
            "source_modes": {
                "replay": bool(config.get("tavily_replay_path")),
                "live": bool(config.get("tavily_api_key")),
            },
            "presets": ["workflow", "react", "plan_execute", "multi_agent"],
            "scenarios": SCENARIOS,
            "budgets": {k: v for k, v in DEFAULT_BUDGET.items() if k.startswith("max_")},
            "browser_base_url": config["browser_base_url"],
            "graph_runtime": manager.capabilities().get("graph_runtime", {}),
        }

    @router.get("/api/runs")
    def runs(limit: int = 50, offset: int = 0, status: str | None = None) -> list:
        return repository.list_runs(min(max(limit, 1), 200), max(offset, 0), status)

    @router.post("/api/runs", status_code=202)
    async def create_run(body: RunRequest) -> dict:
        from .demo.task_inputs import prepare_demo_request
        if not body.goal.strip():
            raise HTTPException(422, "问题不能为空")
        data = body.model_dump(exclude_none=True)
        data["goal"] = body.goal.strip()
        if body.budget is not None:
            allowed = {"max_model_steps", "max_tool_calls", "max_search_rounds", "max_tokens", "max_active_seconds"}
            if set(body.budget) - allowed or any(not math.isfinite(v) or v < 0 for v in body.budget.values()):
                raise HTTPException(422, "预算只允许非负的 max_* 上限")
        return await _resolve(manager.submit(prepare_demo_request(data, artifacts)))

    @router.get("/api/runs/{run_id}")
    async def detail(run_id: str) -> dict:
        return await _resolve(manager.get_detail(run_id))

    @router.get("/api/runs/{run_id}/evidence")
    def evidence(run_id: str) -> list:
        return repository.list_evidence(run_id)

    @router.get("/api/runs/{run_id}/events")
    def events(run_id: str, after: int = 0, limit: int = 200) -> list:
        return repository.list_events(run_id, max(after, 0), min(max(limit, 1), 1000))

    @router.get("/api/runs/{run_id}/stream")
    async def stream(run_id: str, request: Request, after: int = 0) -> StreamingResponse:
        repository.get_run(run_id)
        try:
            cursor = max(after, int(request.headers.get("Last-Event-ID", "0")), 0)
        except ValueError:
            raise HTTPException(400, "Last-Event-ID 必须为事件序号")

        async def generate():
            nonlocal cursor
            idle = 0
            while not await request.is_disconnected():
                batch = await asyncio.to_thread(repository.list_events, run_id, cursor, 200)
                for event in batch:
                    cursor = event["seq"]
                    yield f"id: {cursor}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                state = await asyncio.to_thread(repository.get_run, run_id)
                if not batch and state["status"] in {"completed", "cancelled", "failed"}:
                    break
                idle = 0 if batch else idle + 1
                if idle >= 40:
                    yield ": heartbeat\n\n"
                    idle = 0
                await asyncio.sleep(0.25)

        return StreamingResponse(generate(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def control(run_id: str, body: ControlRequest, action: str) -> dict:
        current = repository.get_run(run_id)
        if body.expected_version is not None and current["version"] != body.expected_version:
            raise HTTPException(409, {"code": "VERSION_CONFLICT", "message": "任务已变化，请刷新后重试"})
        return await _resolve(getattr(manager, action)(run_id))

    @router.post("/api/runs/{run_id}/pause")
    async def pause(run_id: str, body: ControlRequest) -> dict:
        return await control(run_id, body, "pause")

    @router.post("/api/runs/{run_id}/resume")
    async def resume(run_id: str, body: ControlRequest) -> dict:
        return await control(run_id, body, "resume")

    @router.post("/api/runs/{run_id}/input")
    async def supply_input(run_id: str, body: InputRequest) -> dict:
        from .runtime.models import RuntimeRepositoryError
        run = repository.get_run(run_id)
        if run["version"] != body.expected_version:
            raise RuntimeRepositoryError("RUN_VERSION_CONFLICT", "运行版本已变化", 409, run_id=run_id)
        if run["status"] not in {"waiting_input", "paused", "interrupted"}:
            raise RuntimeRepositoryError("INPUT_STATE_CONFLICT", "先暂停运行再补充输入", 409, run_id=run_id)
        approval = next((a for a in reversed(repository.list_approvals(run_id))
                         if a["step_id"] == body.step_id and a["status"] == "pending"), None)
        if approval:
            await manager.decide(approval["approval_id"], "edit", approval["version"],
                                 edited_input=body.arguments)
        else:
            plan = run["plan"]
            step = next((s for s in plan if s["id"] == body.step_id), None)
            if step is None or step.get("status") == "completed":
                raise RuntimeRepositoryError("INPUT_STEP_CONFLICT", "只能修改未完成步骤", 409, run_id=run_id)
            step.update({"args": body.arguments, "status": "pending"})
            repository.update_run(run_id, {"plan": plan, "plan_revision": run["plan_revision"] + 1,
                                           "status": "paused"}, expected_version=body.expected_version)
            repository.append_event(run_id, "plan_updated", {"reason": "human_input", "step_id": body.step_id})
        return manager.get_detail(run_id)

    @router.post("/api/runs/{run_id}/cancel")
    async def cancel(run_id: str, body: ControlRequest) -> dict:
        return await control(run_id, body, "cancel")

    @router.post("/api/approvals/{approval_id}")
    async def decide(approval_id: str, body: DecisionRequest) -> dict:
        return await _resolve(manager.decide(approval_id, body.decision, body.expected_version,
                                            edited_input=body.edited_input, note=body.note))

    @router.post("/api/runs/{run_id}/reconcile")
    async def reconcile(run_id: str, body: ReconcileRequest) -> dict:
        return await _resolve(manager.reconcile(run_id, body.call_key, body.resolution))

    async def browser_control(run_id: str, body: BrowserControlRequest, action: str) -> dict:
        calls = repository.list_tool_calls(run_id)
        owns = any(
            c.get("result", {}).get("output", {}).get("session_id") == body.session_id
            for c in calls if isinstance(c.get("result"), dict)
        )
        if not owns:
            raise HTTPException(404, "浏览器会话不属于该任务")
        if action == "handoff":
            await _resolve(manager.pause(run_id))
            value = await gateway.handoff(body.session_id)
        else:
            value = await gateway.continue_session(body.session_id)
        repository.upsert_browser_session(run_id, {
            "session_id": body.session_id,
            "control_state": value.get("state") or value.get("status") or "needs_observe",
            "observation_id": value.get("observation_id"),
            "url": value.get("url"),
            "metadata": value,
        })
        repository.append_event(run_id, f"browser_{action}", value)
        return value

    @router.post("/api/runs/{run_id}/browser/handoff")
    async def handoff(run_id: str, body: BrowserControlRequest) -> dict:
        return await browser_control(run_id, body, "handoff")

    @router.post("/api/runs/{run_id}/browser/continue")
    async def continue_browser(run_id: str, body: BrowserControlRequest) -> dict:
        return await browser_control(run_id, body, "continue")

    @router.get("/api/artifacts/{artifact_id}")
    def artifact(artifact_id: str) -> Response:
        record = artifacts.get(artifact_id)
        filename = record.get("filename") or artifact_id
        media = "image/png" if filename.endswith(".png") else "application/octet-stream"
        # Filename comes from the validated artifact store; avoid header interpolation.
        return Response(artifacts.read_bytes(artifact_id), media_type=media)

    return router
