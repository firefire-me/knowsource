"""Real process termination, Docker orphan recovery and expired HITL acceptance."""
import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import httpx

from backend.app.api import offline_pipeline
from backend.app.runtime import ArtifactStore, Repository, RuntimeManager
from backend.app.tools.gateway import ToolGateway


def build(root):
    repository = Repository(root)
    artifacts = ArtifactStore(root / "artifacts")
    pipeline = offline_pipeline()
    colima = Path.home() / ".colima/default/docker.sock"
    docker_host = os.getenv("DOCKER_HOST") or (f"unix://{colima}" if colima.exists() else "unix:///var/run/docker.sock")
    gateway = ToolGateway(pipeline.kb, artifacts, {
        "runtime_dir": root, "docker_base_url": docker_host,
        "python_timeout": 15, "browser_headless": True, "browser_base_url": "http://127.0.0.1:8000"})
    def lookup(key):
        response = httpx.get("http://127.0.0.1:8000/api/demo/expenses", timeout=10)
        response.raise_for_status()
        return next((r for r in response.json()["items"] if r["submission_key"] == key), None)
    manager = RuntimeManager(repository, pipeline, gateway, artifacts, {
        "lease_ttl_seconds": 3, "approval_ttl_seconds": 2,
        "browser_base_url": "http://127.0.0.1:8000", "expense_lookup": lookup})
    return manager, gateway


async def wait_for(manager, run_id, statuses, timeout=20):
    async with asyncio.timeout(timeout):
        while True:
            run = manager.repository.get_run(run_id)
            if run["status"] in statuses:
                return run
            await asyncio.sleep(.05)


async def worker(root, mode):
    manager, gateway = build(root)
    await manager.start()
    if mode == "submit":
        original_click = gateway.browser.click
        async def lose_response(parsed, context):
            result = await original_click(parsed, context)
            if result.status == "succeeded":
                (root / "submitted.json").write_text(json.dumps(result.output))
                await asyncio.Event().wait()
            return result
        gateway.browser.click = lose_response
        run = await manager.submit({"goal": "真实提交中断验收", "preset": "plan_execute",
                                    "request_key": mode, "scenario_id": "browser-expense-submit"})
        (root / "ready.json").write_text(json.dumps({"run_id": run["run_id"]}))
        while True:
            for approval in manager.repository.list_approvals(run["run_id"]):
                if approval["status"] == "pending":
                    await manager.decide(approval["approval_id"], "approve", approval["version"])
            await asyncio.sleep(.05)
    code = "while True: pass" if mode == "active" else "print(7)"
    run = await manager.submit({"goal": "真实恢复验收", "preset": "plan_execute",
        "request_key": mode, "plan": [
            {"id": "policy", "tool": "local_search", "args": {"question": "高铁交通"}},
            {"id": "python", "tool": "python_execute", "args": {"code": code, "input_artifact_ids": []}}
        ]})
    await wait_for(manager, run["run_id"], {"waiting_input"})
    (root / "ready.json").write_text(json.dumps({"run_id": run["run_id"]}))
    if mode == "active":
        approval = manager.repository.list_approvals(run["run_id"])[0]
        await manager.decide(approval["approval_id"], "approve", approval["version"])
    await asyncio.Event().wait()


async def validate(output):
    staging = Path.home() / ".cache/knowsource/acceptance"
    staging.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in ("active", "waiting", "submit"):
        with tempfile.TemporaryDirectory(prefix="recovery-", dir=staging) as directory:
            root = Path(directory)
            log = (root / "worker.log").open("w")
            process = subprocess.Popen([sys.executable, __file__, "--worker", mode, "--root", str(root)],
                                       stdout=log, stderr=log, start_new_session=True)
            manager, gateway = build(root)
            try:
                async with asyncio.timeout(25):
                    while not (root / "ready.json").exists():
                        if process.poll() is not None:
                            raise RuntimeError((root / "worker.log").read_text())
                        await asyncio.sleep(.05)
                run_id = json.loads((root / "ready.json").read_text())["run_id"]
                if mode == "active":
                    async with asyncio.timeout(15):
                        while True:
                            containers = await asyncio.to_thread(gateway.python_execute._docker_client().containers.list,
                                filters={"label": "knowsource.run_id=" + run_id})
                            if containers:
                                break
                            await asyncio.sleep(.05)
                if mode == "submit":
                    async with asyncio.timeout(60):
                        while not (root / "submitted.json").exists():
                            if process.poll() is not None:
                                raise RuntimeError((root / "worker.log").read_text())
                            await asyncio.sleep(.05)
                os.killpg(process.pid, signal.SIGKILL)
                await asyncio.to_thread(process.wait, 5)
                await manager.start()
                if mode in {"active", "submit"}:
                    initial = manager.repository.get_run(run_id)
                    recovered = await wait_for(manager, run_id, {"interrupted"}, 8)
                    # The recovery event is emitted after scoped Docker cleanup.
                    async with asyncio.timeout(8):
                        while not any(e["type"] == "run_interrupted" for e in manager.repository.list_events(run_id)):
                            await asyncio.sleep(.05)
                    remaining = await asyncio.to_thread(gateway.python_execute._docker_client().containers.list,
                        all=True, filters={"label": "knowsource.run_id=" + run_id})
                    assert not remaining
                    if mode == "active":
                        rows.append({"id": "hard_kill_active_worker", "passed": recovered["status"] == "interrupted",
                                     "initial_status": initial["status"], "orphan_containers": len(remaining)})
                    else:
                        call = next(c for c in manager.repository.list_tool_calls(run_id) if c["status"] == "unknown_effect")
                        try:
                            await manager.resume(run_id)
                            raise AssertionError("Unconfirmed submit was resumed")
                        except Exception as exc:
                            assert getattr(exc, "code", "") == "RECONCILIATION_REQUIRED"
                        await manager.reconcile(run_id, call["call_key"], "confirmed")
                        await manager.resume(run_id)
                        final = await wait_for(manager, run_id, {"completed", "failed"})
                        assert final["status"] == "completed", final.get("error")
                        assert len([c for c in manager.repository.list_tool_calls(run_id)
                                    if c["tool_name"] == "browser_click"]) == 1
                        key = json.loads((root / "submitted.json").read_text())["submission_key"]
                        records = httpx.get("http://127.0.0.1:8000/api/demo/expenses").json()["items"]
                        assert len([r for r in records if r["submission_key"] == key]) == 1
                        rows.append({"id": "hard_kill_after_real_submit_reconcile_resume", "passed": True,
                                     "external_records": 1, "submit_calls": 1, "answer": final["result"]["answer_text"]})
                else:
                    old = manager.repository.list_approvals(run_id)[0]
                    async with asyncio.timeout(5):
                        while time.time() <= __import__("datetime").datetime.fromisoformat(
                                old["expires_at"].replace("Z", "+00:00")).timestamp():
                            await asyncio.sleep(.05)
                    await manager.resume(run_id)
                    await wait_for(manager, run_id, {"waiting_input"})
                    new = manager.repository.list_approvals(run_id)[-1]
                    assert new["approval_id"] != old["approval_id"]
                    assert manager.repository.list_approvals(run_id)[0]["status"] == "expired"
                    await manager.decide(new["approval_id"], "approve", new["version"])
                    final = await wait_for(manager, run_id, {"completed", "failed"})
                    calls = manager.repository.list_tool_calls(run_id)
                    assert final["status"] == "completed", final.get("error")
                    assert len([c for c in calls if c["tool_name"] == "local_search"]) == 1
                    assert len([c for c in calls if c["tool_name"] == "python_execute"]) == 1
                    rows.append({"id": "restart_waiting_approval_and_expiry", "passed": True,
                                 "checkpoint_count": len(manager.get_detail(run_id)["checkpoints"]),
                                 "read_calls": 1, "python_calls": 1})
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    await asyncio.to_thread(process.wait, 5)
                log.close()
                await manager.close()
    report = {"mode": "real_process_sigkill_docker_sqlite", "rows": rows,
              "passed": sum(r["passed"] for r in rows), "total": len(rows)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["active", "waiting", "submit"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".trae/runs/recovery-acceptance.json"))
    args = parser.parse_args()
    asyncio.run(worker(args.root, args.worker) if args.worker else validate(args.output))
