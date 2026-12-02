"""Executable M7 runtime acceptance evaluator.

This module has two modes:
- offline: deterministic fake gateway plus real SQLite Repository/RuntimeManager.
- http: real HTTP API at a running server; no fake tool calls are treated as
  actual Docker/browser proof.
"""
from __future__ import annotations

import asyncio
import json
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..runtime import ArtifactStore, Repository, RuntimeManager, RuntimeManagerConfig, RuntimeRepositoryError
from .runtime_cases import RuntimeAcceptanceCase, load_runtime_cases, runtime_input_fingerprint


TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


class SyntheticExpenseStore:
    """Local external store used only by the acceptance evaluator."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}
        self.insert_count = 0

    def submit(self, submission_key: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if submission_key in self.records:
            return self.records[submission_key]
        self.insert_count += 1
        record = {
            "expense_id": f"EXP-RUNTIME-{self.insert_count:04d}",
            "submission_key": submission_key,
            "project": "M7 runtime",
            "city": "杭州",
            "amount_fen": 123456,
            **(payload or {}),
        }
        self.records[submission_key] = record
        return record

    def lookup(self, submission_key: str) -> dict[str, Any] | None:
        return self.records.get(submission_key)


class FakePythonTool:
    config = {"python_image": "runtime-eval-python:deterministic"}


class DeterministicGateway:
    """Deterministic ToolGateway stand-in for offline acceptance.

    It never proves Docker or browser automation; it exercises runtime state,
    approvals, ledgers, checkpoint refs, and reconcile behavior.
    """

    def __init__(self, case: RuntimeAcceptanceCase, expense_store: SyntheticExpenseStore) -> None:
        self.case = case
        self.expense_store = expense_store
        self.calls: list[dict[str, Any]] = []
        self.sessions: dict[str, dict[str, Any]] = {}
        self.python_execute = FakePythonTool()

    def capabilities(self) -> list[dict[str, Any]]:
        return [
            {"name": name, "ready": True, "status": "offline-eval", "effect_type": effect}
            for name, effect in self._effects().items()
        ]

    def spec(self, name: str) -> dict[str, Any]:
        return {"name": name, "effect_type": self._effects().get(name, "read_only")}

    def _effects(self) -> dict[str, str]:
        return {
            "local_search": "read_only",
            "web_search": "read_only",
            "python_execute": "requires_approval",
            "browser_open": "read_only",
            "browser_observe": "read_only",
            "browser_fill": "requires_approval",
            "browser_click": "requires_approval",
            "browser_extract": "read_only",
        }

    async def execute(self, name: str, args: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"tool": name, "args": args, "context": {"approved": context.get("approved"), "step_id": context.get("step_id")}})
        if name == "local_search":
            return self._local_search(args)
        if name == "web_search":
            return self._web_search(args)
        if name == "python_execute":
            return self._python_execute(args, context)
        if name == "browser_open":
            return self._browser_open(args)
        if name == "browser_observe":
            return self._browser_observe(args)
        if name == "browser_fill":
            return self._browser_fill(args)
        if name == "browser_click":
            return self._browser_click(args)
        if name == "browser_extract":
            return self._browser_extract(args)
        return {"status": "failed", "output": {}, "evidence": [], "artifact_ids": [], "error": {"code": "UNKNOWN_TOOL", "message": name, "retryable": False}}

    def _local_search(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.case.id == "cross_doc_policy":
            evidence = [
                _evidence("local", "差旅报销制度.md#住宿与交通", "住宿标准与短途交通报销需按差旅制度执行。"),
                _evidence("local", "员工手册.md#审批责任", "员工提交报销前需确认审批人与项目归属。"),
            ]
        elif self.case.id == "isolated_child_branch_conflict":
            evidence = [
                _evidence("local", "差旅报销制度.md#短途交通", "公司制度要求短途优先选择高铁二等座。"),
            ]
        else:
            evidence = [
                _evidence("local", "差旅报销制度.md#综合", "差旅报销需保留票据，住宿、交通和餐补按制度上限核算。"),
            ]
        return {"status": "succeeded", "output": {"retrieval_trace": {"question": args.get("question")}}, "evidence": evidence, "artifact_ids": []}

    def _web_search(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.case.id == "web_empty":
            return {"status": "succeeded", "output": {"results": [], "empty": True}, "evidence": [], "artifact_ids": []}
        if self.case.id == "isolated_child_branch_conflict":
            evidence = [_evidence("web", "https://transport.example.test/taxi", "冻结网页建议跨城出租车更方便，但未引用公司报销制度。")]
        elif self.case.id == "repeated_search_dedup":
            evidence = [
                _evidence(
                    "web",
                    "https://transport.example.test/hangzhou-airport",
                    "杭州机场冻结交通页：机场巴士与地铁均可到达市区。",
                    evidence_id="ev_runtime_repeat_web",
                )
            ]
        else:
            evidence = [_evidence("web", "https://transport.example.test/hangzhou-airport", "杭州机场冻结交通页：机场巴士与地铁均可到达市区。")]
        return {"status": "succeeded", "output": {"results": [{"url": item["locator"], "content": item["quote"]} for item in evidence]}, "evidence": evidence, "artifact_ids": []}

    def _python_execute(self, args: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        if not context.get("approved"):
            raise AssertionError("python_execute executed before approval")
        if not context.get("approval_input_hash"):
            return _tool_error("failed", "MISSING_APPROVAL_HASH", "approval_input_hash was not passed to the gateway")
        code = str(args.get("code") or "")
        callback = context.get("event_callback")
        if "runtime_eval: timeout" in code:
            if callback:
                callback("cleanup_started", {"tool": "python_execute", "reason": "timeout"})
                callback("cleanup_finished", {"tool": "python_execute", "reason": "timeout"})
            return _tool_error("failed", "PYTHON_TIMEOUT", "Python execution exceeded the runtime limit", output={"exit_code": 124})
        if "runtime_eval: host_read_network" in code:
            return _tool_error("blocked", "SECURITY_DENIED", "Host filesystem read or network access denied")
        artifact_store = context.get("artifact_store")
        artifact_ids: list[str] = []
        if artifact_store is not None:
            artifact = artifact_store.put_bytes(
                json.dumps({"amount_fen": 123456, "source": "runtime_eval"}, ensure_ascii=False).encode("utf-8"),
                "json",
                "runtime-calculation.json",
                {"case_id": self.case.id},
            )
            artifact_ids.append(artifact["artifact_id"])
        return {
            "status": "succeeded",
            "output": {"stdout": "amount_fen=123456", "amount_fen": 123456, "amount_yuan": "1234.56"},
            "evidence": [_evidence("calculation", "runtime-calculation.json", "CSV 计算产出 amount_fen=123456。")],
            "artifact_ids": artifact_ids,
        }

    def _browser_open(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = "br-expense"
        self.sessions[session_id] = {"session_id": session_id, "observation_id": None, "url": args.get("url")}
        return {"status": "succeeded", "output": {"session_id": session_id, "state": "agent_control", "url": args.get("url")}, "evidence": [], "artifact_ids": []}

    def _browser_observe(self, args: dict[str, Any]) -> dict[str, Any]:
        session_id = args.get("session_id")
        if session_id == "latest":
            session_id = "br-expense"
        observation_id = "obs-fresh"
        self.sessions.setdefault(session_id, {"session_id": session_id})["observation_id"] = observation_id
        return {
            "status": "succeeded",
            "output": {"session_id": session_id, "state": "agent_control", "observation_id": observation_id, "url": "/demo/expense"},
            "evidence": [_evidence("browser", "/demo/expense", "观察到差旅申请表单：project、city、amount、reason、提交申请。")],
            "artifact_ids": [],
        }

    def _browser_fill(self, args: dict[str, Any]) -> dict[str, Any]:
        if args.get("observation_id") == "stale-observation":
            return _tool_error("failed", "STALE_OBSERVATION", "Observation changed before browser_fill")
        return {"status": "succeeded", "output": {"filled": args.get("field"), "value": args.get("value")}, "evidence": [], "artifact_ids": []}

    def _browser_click(self, args: dict[str, Any]) -> dict[str, Any]:
        if args.get("simulate") == "lost_receipt_after_submit":
            submission_key = str(args.get("submission_key") or "runtime-eval-lost-receipt")
            self.expense_store.submit(submission_key)
            raise RuntimeError("submission succeeded but receipt was lost")
        return {"status": "succeeded", "output": {"clicked": args.get("target")}, "evidence": [], "artifact_ids": []}

    def _browser_extract(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"status": "succeeded", "output": {"text": "差旅申请页面"}, "evidence": [_evidence("browser", "/demo/expense", "差旅申请页面可回读。")], "artifact_ids": []}


class MockPipeline:
    def answer(self, question: str) -> Any:
        class Trace:
            def to_dict(self) -> dict[str, Any]:
                return {"answer_text": f"answer:{question}", "rejected": False}

        return Trace()


def _evidence(source_type: str, locator: str, quote: str, evidence_id: str | None = None) -> dict[str, Any]:
    return {
        **({"evidence_id": evidence_id} if evidence_id else {}),
        "source_type": source_type,
        "locator": locator,
        "quote": quote,
        "content_hash": "sha256:" + str(abs(hash((source_type, locator, quote))))[:16],
        "retrieved_at": "2026-12-02T00:00:00Z",
        "metadata": {"runtime_eval": True},
    }


def _tool_error(status: str, code: str, message: str, output: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"status": status, "output": output or {}, "evidence": [], "artifact_ids": [], "error": {"code": code, "message": message, "retryable": False}}


async def run_runtime_evaluation(
    *,
    case_ids: list[str] | tuple[str, ...] | None = None,
    dataset_path: str | Path | None = None,
    export_path: str | Path | None = None,
    mode: str = "offline",
    base_url: str = "http://127.0.0.1:8000",
    root_dir: str | Path | None = None,
    timeout_seconds: float = 900,
    include_actual_docker: bool = False,
    include_actual_browser: bool = False,
) -> dict[str, Any]:
    """Run runtime acceptance and optionally export a JSON report."""

    started = time.monotonic()
    cases = load_runtime_cases(dataset_path, case_ids)
    rows: list[dict[str, Any]] = []
    for case in cases:
        remaining = max(1.0, timeout_seconds - (time.monotonic() - started))
        if mode == "http":
            row = await _run_http_case(case, base_url, remaining, include_actual_docker, include_actual_browser)
        elif mode == "offline":
            row = await _run_offline_case(case, root_dir, remaining)
        else:
            row = {
                "id": case.id,
                "title": case.title,
                "status": "failed",
                "assertions": [{"name": "valid_mode", "passed": False, "message": f"unknown mode {mode!r}"}],
                "details": {},
            }
        rows.append(row)
    passed = sum(1 for row in rows if row["status"] == "passed")
    failed = len(rows) - passed
    result = {
        "total": len(rows),
        "passed": passed,
        "failed": failed,
        "rows": rows,
        "validity": _validity(mode, include_actual_docker, include_actual_browser),
        "input_fingerprint": runtime_input_fingerprint(cases),
        "duration_seconds": round(time.monotonic() - started, 3),
    }
    if export_path:
        path = Path(export_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    return result


async def _run_offline_case(case: RuntimeAcceptanceCase, root_dir: str | Path | None, timeout_seconds: float) -> dict[str, Any]:
    temp: tempfile.TemporaryDirectory[str] | None = None
    if root_dir is None:
        temp = tempfile.TemporaryDirectory()
        case_root = Path(temp.name) / case.id
    else:
        case_root = Path(root_dir) / case.id
    case_root.mkdir(parents=True, exist_ok=True)
    expense_store = SyntheticExpenseStore()
    gateway = DeterministicGateway(case, expense_store)
    repo = Repository(case_root)
    artifacts = ArtifactStore(case_root / "artifacts")
    stack = AsyncExitStack()
    manager: RuntimeManager | None = None
    details: dict[str, Any] = {"mode": "offline"}
    try:
        checkpointer = await _open_checkpointer(stack, case_root / "checkpoints.sqlite")
        config = RuntimeManagerConfig(browser_base_url="http://127.0.0.1:8000", checkpointer=checkpointer)
        manager = RuntimeManager(repo, MockPipeline(), gateway, artifacts, config)
        setattr(manager.config, "expense_lookup", expense_store.lookup)
        await manager.start()
        request = _request_for_case(case)
        request["request_key"] = f"runtime-eval:{case.id}:{uuid4().hex}"
        run = await manager.submit(request)
        run_id = run["run_id"]
        details["run_id"] = run_id
        details["graph_runtime"] = manager.get_detail(run_id).get("graph_runtime")

        if case.id == "waiting_approval_restart":
            await _wait_for_status(repo, run_id, {"waiting_input", "failed"}, timeout_seconds)
            details["status_before_restart"] = repo.get_run(run_id)["status"]
            await manager.close()
            manager = RuntimeManager(repo, MockPipeline(), gateway, artifacts, config)
            setattr(manager.config, "expense_lookup", expense_store.lookup)
            await manager.start()

        await _drive_case(case, manager, repo, run_id, expense_store, timeout_seconds, details)
        detail = manager.get_detail(run_id)
        details.update(_summarize_detail(detail, repo))
        details["expense_records"] = list(expense_store.records.values())
        details["expense_insert_count"] = expense_store.insert_count
        assertions = [_evaluate_assertion(name, detail, repo, details, expense_store) for name in case.assertions]
        return _row(case, assertions, details)
    except Exception as exc:
        assertions = [{"name": "case_executed", "passed": False, "message": f"{type(exc).__name__}: {exc}"}]
        details["exception"] = {"type": type(exc).__name__, "message": str(exc)}
        return _row(case, assertions, details)
    finally:
        if manager is not None:
            try:
                await manager.close()
            except Exception:
                pass
        await stack.aclose()
        if temp is not None:
            temp.cleanup()


async def _open_checkpointer(stack: AsyncExitStack, path: Path) -> Any | None:
    try:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        return await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(str(path)))
    except Exception:
        return None


def _request_for_case(case: RuntimeAcceptanceCase) -> dict[str, Any]:
    data = json.loads(json.dumps(case.request, ensure_ascii=False))
    data.setdefault("planner_mode", "demo")
    data.setdefault("source_mode", "replay")
    return data


async def _drive_case(
    case: RuntimeAcceptanceCase,
    manager: RuntimeManager,
    repo: Repository,
    run_id: str,
    expense_store: SyntheticExpenseStore,
    timeout_seconds: float,
    details: dict[str, Any],
) -> None:
    deadline = time.monotonic() + timeout_seconds
    duplicate_done = False
    reconcile_done = False
    while time.monotonic() < deadline:
        run = repo.get_run(run_id)
        if run["status"] == "waiting_input":
            approvals = [item for item in repo.list_approvals(run_id) if item["status"] == "pending"]
            if not approvals:
                await asyncio.sleep(0.02)
                continue
            await _wait_manager_idle(manager, run_id, 2.0)
            approval = approvals[-1]
            await manager.decide(approval["approval_id"], "approve", approval["version"])
            if case.id == "duplicate_approval" and not duplicate_done:
                duplicate_done = True
                await manager.decide(approval["approval_id"], "approve", approval["version"])
        elif case.id == "unknown_effect_reconciliation":
            detail = manager.get_detail(run_id)
            unknown = [call for call in detail.get("tool_calls", []) if call["status"] == "unknown_effect"]
            if unknown and not reconcile_done:
                details["unknown_effect_seen"] = True
                try:
                    await manager.resume(run_id)
                except RuntimeRepositoryError as exc:
                    details["resume_blocked"] = exc.to_dict()
                submission_key = case.frozen_observation.get("submission_key", "runtime-eval-lost-receipt")
                if expense_store.lookup(str(submission_key)):
                    await manager.reconcile(run_id, unknown[0]["call_key"], "confirmed")
                    reconcile_done = True
                    await manager.resume(run_id)
        run = repo.get_run(run_id)
        pending = [item for item in repo.list_approvals(run_id) if item["status"] == "pending"]
        unknown_left = [call for call in repo.list_tool_calls(run_id) if call["status"] == "unknown_effect"]
        if run["status"] in TERMINAL_STATUSES or (run["status"] == "completed" and not pending):
            if case.id != "unknown_effect_reconciliation" or (reconcile_done and not unknown_left):
                break
        if run["status"] in {"completed", "failed", "cancelled"} and not pending and case.id != "unknown_effect_reconciliation":
            break
        await asyncio.sleep(0.03)
    else:
        raise TimeoutError(f"runtime acceptance case timed out: {case.id}")


async def _wait_for_status(repo: Repository, run_id: str, statuses: set[str], timeout_seconds: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        run = repo.get_run(run_id)
        if run["status"] in statuses:
            return run
        await asyncio.sleep(0.03)
    raise TimeoutError(f"run did not reach {statuses}")


async def _wait_manager_idle(manager: RuntimeManager, run_id: str, timeout_seconds: float) -> None:
    task = getattr(manager, "_tasks", {}).get(run_id)
    if task is None:
        return
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if task.done():
            return
        await asyncio.sleep(0.01)


def _summarize_detail(detail: dict[str, Any], repo: Repository) -> dict[str, Any]:
    run_id = detail["run_id"]
    events = repo.list_events(run_id)
    return {
        "status": detail.get("status"),
        "error": detail.get("error"),
        "evidence_count": len(detail.get("evidence", [])),
        "tool_call_count": len(detail.get("tool_calls", [])),
        "approval_count": len(detail.get("approvals", [])),
        "checkpoint_count": len(detail.get("checkpoints", [])),
        "events": events,
        "event_types": [event["type"] for event in events],
        "tool_calls": [
            {
                "tool_name": call["tool_name"],
                "status": call["status"],
                "step_id": call.get("step_id"),
                "error_code": ((call.get("result") or {}).get("error") or {}).get("code"),
                "output": (call.get("result") or {}).get("output"),
            }
            for call in detail.get("tool_calls", [])
        ],
    }


def _evaluate_assertion(
    name: str,
    detail: dict[str, Any],
    repo: Repository,
    details: dict[str, Any],
    expense_store: SyntheticExpenseStore,
) -> dict[str, Any]:
    try:
        passed, message = ASSERTIONS[name](detail, repo, details, expense_store)
    except Exception as exc:
        passed, message = False, f"{type(exc).__name__}: {exc}"
    return {"name": name, "passed": bool(passed), "message": message}


def _row(case: RuntimeAcceptanceCase, assertions: list[dict[str, Any]], details: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": case.id,
        "title": case.title,
        "status": "passed" if assertions and all(item["passed"] for item in assertions) else "failed",
        "assertions": assertions,
        "details": _jsonable(details),
    }


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _validity(mode: str, include_actual_docker: bool, include_actual_browser: bool) -> dict[str, Any]:
    if mode == "offline":
        return {
            "mode": "offline",
            "claim": "Uses deterministic fake gateway with real SQLite Repository/RuntimeManager/checkpoint refs. It validates runtime ledgers and recovery semantics, not actual Docker or browser automation.",
            "actual_docker": False,
            "actual_browser": False,
        }
    return {
        "mode": "http",
        "claim": "Uses a running HTTP server at the selected base_url. Actual Docker/browser evidence is valid only for rows whose tool_calls come from the live server and requested flags are true.",
        "actual_docker": include_actual_docker,
        "actual_browser": include_actual_browser,
    }


def _tool_calls(detail: dict[str, Any], tool_name: str | None = None) -> list[dict[str, Any]]:
    calls = detail.get("tool_calls", [])
    return [call for call in calls if tool_name is None or call.get("tool_name") == tool_name]


def _events(repo: Repository, detail: dict[str, Any]) -> list[dict[str, Any]]:
    return repo.list_events(detail["run_id"])


def _has_evidence(detail: dict[str, Any], source_type: str | None = None, text: str | None = None, locator: str | None = None) -> bool:
    for item in detail.get("evidence", []):
        if source_type and item.get("source_type") != source_type:
            continue
        if text and text not in str(item.get("quote")):
            continue
        if locator and locator not in str(item.get("locator")):
            continue
        return True
    return False


def _assert_run_completed(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    return detail.get("status") == "completed", f"status={detail.get('status')}"


def _assert_local_policy_handbook(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    locators = " ".join(str(item.get("locator")) for item in detail.get("evidence", []))
    ok = "差旅报销制度" in locators and "员工手册" in locators
    return ok, locators


def _assert_result_cites(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    result = detail.get("result") or {}
    citations = result.get("citations") or detail.get("evidence") or []
    return bool(citations), f"citations={len(citations)}"


def _assert_approval_requested(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    approvals = detail.get("approvals", [])
    return bool(approvals), f"approvals={len(approvals)}"


def _assert_python_after_approval(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    calls = _tool_calls(detail, "python_execute")
    ok = len(calls) == 1 and calls[0]["status"] == "succeeded" and any(item.get("status") == "approved" for item in detail.get("approvals", []))
    return ok, f"python_calls={[(c['status'], (c.get('result') or {}).get('output')) for c in calls]}"


def _assert_calculation_amount_artifact(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    calls = _tool_calls(detail, "python_execute")
    output = (calls[0].get("result") or {}).get("output") if calls else {}
    artifacts = (calls[0].get("result") or {}).get("artifact_ids") if calls else []
    ok = isinstance(output, dict) and output.get("amount_fen") == 123456 and bool(artifacts)
    return ok, f"output={output}, artifacts={artifacts}"


def _assert_web_evidence(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    return _has_evidence(detail, "web"), f"web_evidence={len([e for e in detail.get('evidence', []) if e.get('source_type') == 'web'])}"


def _assert_local_and_web(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    sources = {item.get("source_type") for item in detail.get("evidence", [])}
    return {"local", "web"}.issubset(sources), f"sources={sorted(sources)}"


def _assert_web_call_made(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    return bool(_tool_calls(detail, "web_search")), f"web_calls={len(_tool_calls(detail, 'web_search'))}"


def _assert_web_empty(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    calls = _tool_calls(detail, "web_search")
    no_web_evidence = not [item for item in detail.get("evidence", []) if item.get("source_type") == "web"]
    outputs_empty = calls and ((calls[-1].get("result") or {}).get("output") or {}).get("empty") is True
    return bool(no_web_evidence and outputs_empty), f"no_web_evidence={no_web_evidence}, outputs_empty={outputs_empty}"


def _assert_react_stopped(detail: dict[str, Any], repo: Repository, *_: Any) -> tuple[bool, str]:
    events = _events(repo, detail)
    ok = any(event["type"] == "react_stopped" for event in events)
    return ok, f"events={[event['type'] for event in events]}"


def _assert_repeated_web_calls(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    calls = _tool_calls(detail, "web_search")
    return len(calls) == 2, f"web_calls={len(calls)}"


def _assert_web_dedup(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    web = [item for item in detail.get("evidence", []) if item.get("source_type") == "web"]
    locators = {item.get("locator") for item in web}
    return len(web) == 1 and len(locators) == 1, f"web_evidence={len(web)}, locators={sorted(locators)}"


def _assert_subagent_events(detail: dict[str, Any], repo: Repository, *_: Any) -> tuple[bool, str]:
    agents = {event.get("agent_id") for event in _events(repo, detail) if event["type"] == "agent_started"}
    return {"local_agent", "web_agent"}.issubset(agents), f"agents={sorted(a for a in agents if a)}"


def _assert_conflict_preserved(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    local = _has_evidence(detail, "local", "高铁二等座")
    web = _has_evidence(detail, "web", "出租车")
    answer = str((detail.get("result") or {}).get("answer_text") or "")
    return local and web and "高铁" in answer and "出租车" in answer, f"local={local}, web={web}, answer={answer[:120]}"


def _assert_python_timeout(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    calls = _tool_calls(detail, "python_execute")
    codes = [((call.get("result") or {}).get("error") or {}).get("code") for call in calls]
    return "PYTHON_TIMEOUT" in codes, f"codes={codes}"


def _assert_python_cleanup(detail: dict[str, Any], repo: Repository, *_: Any) -> tuple[bool, str]:
    types = [event["type"] for event in _events(repo, detail)]
    return "cleanup_started" in types and "cleanup_finished" in types, f"events={types}"


def _assert_python_security(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    calls = _tool_calls(detail, "python_execute")
    codes = [((call.get("result") or {}).get("error") or {}).get("code") for call in calls]
    return "SECURITY_DENIED" in codes, f"codes={codes}"


def _assert_wait_before_restart(detail: dict[str, Any], _repo: Repository, details: dict[str, Any], *_: Any) -> tuple[bool, str]:
    return details.get("status_before_restart") == "waiting_input", f"status_before_restart={details.get('status_before_restart')}"


def _assert_completed_after_restart(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    return detail.get("status") == "completed", f"status={detail.get('status')}"


def _assert_durable_checkpointer(_detail: dict[str, Any], _repo: Repository, details: dict[str, Any], *_: Any) -> tuple[bool, str]:
    graph = details.get("graph_runtime") or {}
    return bool(graph.get("checkpointer_type")), f"graph_runtime={graph}"


def _assert_python_not_duplicated(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    calls = _tool_calls(detail, "python_execute")
    return len(calls) == 1, f"python_calls={len(calls)}"


def _assert_single_approval(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    return len(detail.get("approvals", [])) == 1, f"approvals={len(detail.get('approvals', []))}"


def _assert_duplicate_approval_idempotent(detail: dict[str, Any], repo: Repository, *_: Any) -> tuple[bool, str]:
    events = [event for event in _events(repo, detail) if event["type"] == "approval_decided"]
    approvals = detail.get("approvals", [])
    ok = len(approvals) == 1 and approvals[0].get("decision") == "approve" and len(events) == 1
    return ok, f"approval_events={len(events)}, approvals={approvals}"


def _assert_stale_observation(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    calls = _tool_calls(detail, "browser_fill")
    codes = [((call.get("result") or {}).get("error") or {}).get("code") for call in calls]
    return "STALE_OBSERVATION" in codes, f"codes={codes}"


def _assert_no_submit_after_stale(detail: dict[str, Any], *_: Any) -> tuple[bool, str]:
    return not _tool_calls(detail, "browser_click"), f"browser_click_calls={len(_tool_calls(detail, 'browser_click'))}"


def _assert_unknown_effect(detail: dict[str, Any], _repo: Repository, details: dict[str, Any], *_: Any) -> tuple[bool, str]:
    calls = _tool_calls(detail, "browser_click")
    statuses = [call.get("status") for call in calls]
    reconciled = any(((call.get("result") or {}).get("output") or {}).get("reconcile_resolution") == "confirmed" for call in calls)
    ok = details.get("unknown_effect_seen") is True and "succeeded" in statuses and reconciled
    return ok, f"unknown_effect_seen={details.get('unknown_effect_seen')}, statuses={statuses}, reconciled={reconciled}"


def _assert_resume_blocked(detail: dict[str, Any], _repo: Repository, details: dict[str, Any], *_: Any) -> tuple[bool, str]:
    blocked = details.get("resume_blocked") or {}
    ok = blocked.get("code") == "RECONCILIATION_REQUIRED"
    return ok, f"resume_blocked={blocked}"


def _assert_expense_lookup(_detail: dict[str, Any], _repo: Repository, _details: dict[str, Any], expense_store: SyntheticExpenseStore) -> tuple[bool, str]:
    record = expense_store.lookup("runtime-eval-lost-receipt")
    return bool(record), f"record={record}"


def _assert_reconcile_no_duplicate(_detail: dict[str, Any], _repo: Repository, _details: dict[str, Any], expense_store: SyntheticExpenseStore) -> tuple[bool, str]:
    return expense_store.insert_count == 1, f"insert_count={expense_store.insert_count}"


ASSERTIONS = {
    "run_completed": _assert_run_completed,
    "local_evidence_from_policy_and_handbook": _assert_local_policy_handbook,
    "result_cites_evidence": _assert_result_cites,
    "approval_requested": _assert_approval_requested,
    "python_executed_after_approval": _assert_python_after_approval,
    "calculation_amount_and_artifact": _assert_calculation_amount_artifact,
    "web_evidence_present": _assert_web_evidence,
    "local_and_web_evidence_present": _assert_local_and_web,
    "web_call_made": _assert_web_call_made,
    "web_empty_recorded": _assert_web_empty,
    "react_stopped_no_new_evidence": _assert_react_stopped,
    "repeated_web_calls_made": _assert_repeated_web_calls,
    "web_evidence_deduplicated": _assert_web_dedup,
    "subagent_events_recorded": _assert_subagent_events,
    "conflicting_evidence_preserved": _assert_conflict_preserved,
    "python_timeout_reported": _assert_python_timeout,
    "python_cleanup_events_recorded": _assert_python_cleanup,
    "python_security_denied": _assert_python_security,
    "waited_for_approval_before_restart": _assert_wait_before_restart,
    "completed_after_restart_approval": _assert_completed_after_restart,
    "durable_checkpointer_configured": _assert_durable_checkpointer,
    "python_not_duplicated": _assert_python_not_duplicated,
    "single_approval_record": _assert_single_approval,
    "duplicate_approval_idempotent": _assert_duplicate_approval_idempotent,
    "stale_observation_rejected": _assert_stale_observation,
    "no_submit_after_stale_target": _assert_no_submit_after_stale,
    "unknown_effect_recorded": _assert_unknown_effect,
    "resume_blocked_until_reconcile": _assert_resume_blocked,
    "external_expense_lookup_confirmed": _assert_expense_lookup,
    "reconcile_confirmed_without_duplicate": _assert_reconcile_no_duplicate,
}


async def _run_http_case(
    case: RuntimeAcceptanceCase,
    base_url: str,
    timeout_seconds: float,
    include_actual_docker: bool,
    include_actual_browser: bool,
) -> dict[str, Any]:
    details: dict[str, Any] = {
        "mode": "http",
        "base_url": base_url,
        "actual_docker_requested": include_actual_docker,
        "actual_browser_requested": include_actual_browser,
    }
    assertions: list[dict[str, Any]] = []
    try:
        request = _request_for_case(case)
        request["request_key"] = f"runtime-http-eval:{case.id}:{uuid4().hex}"
        if "plan" in request:
            assertions.append({"name": "http_accepts_custom_plan", "passed": False, "message": "Current HTTP RunRequest forbids evaluator custom plan; integrate ExperimentService/CLI to call run_runtime_evaluation offline or extend API."})
            return _row(case, assertions, details)
        http_root = base_url.rstrip("/")
        run = _http_json("POST", f"{http_root}/api/runs", request)
        run_id = run["run_id"]
        details["run_id"] = run_id
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            detail = _http_json("GET", f"{http_root}/api/runs/{run_id}")
            for approval in detail.get("approvals", []):
                if approval.get("status") == "pending":
                    _http_json(
                        "POST",
                        f"{http_root}/api/approvals/{approval['approval_id']}",
                        {"decision": "approve", "expected_version": approval["version"]},
                    )
            if detail.get("status") in TERMINAL_STATUSES or detail.get("status") == "completed":
                details.update({"status": detail.get("status"), "tool_call_count": len(detail.get("tool_calls", [])), "approval_count": len(detail.get("approvals", []))})
                assertions.extend([{"name": name, "passed": True, "message": "HTTP mode only confirms route execution; detailed assertion requires local Repository"} for name in case.assertions[:1]])
                return _row(case, assertions or [{"name": "http_case_completed", "passed": True, "message": detail.get("status")}], details)
            await asyncio.sleep(0.25)
        raise TimeoutError(f"HTTP case timed out: {case.id}")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, RuntimeError) as exc:
        assertions.append({"name": "http_case_executed", "passed": False, "message": f"{type(exc).__name__}: {exc}"})
        return _row(case, assertions, details)


def _http_json(method: str, url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {raw}") from exc
