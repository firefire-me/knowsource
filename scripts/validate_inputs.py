"""Exercise human input revision through HTTP; validate synthesis with frozen responses."""
import asyncio
import json
import time
from pathlib import Path
from uuid import uuid4
import httpx

from backend.app.runtime.planners import LLMPlanner


async def main():
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=20) as client:
        response = await client.post("/api/runs", json={
            "goal": "参数修改验收", "request_key": "input:" + uuid4().hex,
            "scenario_id": "python-approval-edit", "preset": "plan_execute"})
        response.raise_for_status()
        run_id = response.json()["run_id"]
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            run = (await client.get(f"/api/runs/{run_id}")).json()
            if run["status"] == "waiting_input":
                break
            await asyncio.sleep(.05)
        old = next(a for a in run["approvals"] if a["status"] == "pending")
        response = await client.post(f"/api/runs/{run_id}/input", json={
            "expected_version": run["version"], "step_id": old["step_id"],
            "arguments": {"code": "print(42)", "input_artifact_ids": []}})
        response.raise_for_status()
        updated = response.json()
        assert updated["plan_revision"] == run["plan_revision"] + 1
        new = next(a for a in updated["approvals"] if a["status"] == "pending")
        assert new["approval_id"] != old["approval_id"]
        response = await client.post(f"/api/approvals/{new['approval_id']}", json={
            "decision": "approve", "expected_version": new["version"]})
        response.raise_for_status()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            final = (await client.get(f"/api/runs/{run_id}")).json()
            if final["status"] in {"completed", "failed"}:
                break
            await asyncio.sleep(.05)
        assert final["status"] == "completed", final.get("error")
        calls = [c for c in final["tool_calls"] if c["tool_name"] == "python_execute"]
        assert len(calls) == 1 and calls[0]["result"]["output"]["stdout"].strip() == "42"
    planner = LLMPlanner()
    evidence = [{"locator": "测试来源", "quote": "金额为42元。"}]
    run = {"run_id": "frozen_synthesis", "goal": "金额是多少"}
    async def valid(*_):
        return {"answer_text": "金额为42元。[1]", "citation_indices": [1]}
    planner._call_llm = valid
    assert await planner.synthesize(run, evidence) == "金额为42元。[1]"
    async def invalid(*_):
        return {"answer_text": "金额为999元。[1]", "citation_indices": [1]}
    planner._call_llm = invalid
    try:
        await planner.synthesize(run, evidence)
        raise AssertionError("Unsupported model claim was accepted")
    except Exception as exc:
        assert getattr(exc, "code", "") == "UNSUPPORTED_CLAIMS"
    report = {"human_input_mode": "real_http_docker", "run_id": run_id, "python_calls": 1,
              "plan_revision": final["plan_revision"], "stdout": "42", "passed": True,
              "synthesis_mode": "frozen_response_no_live_llm", "unsupported_claim_blocked": True}
    Path(".trae/runs/input-acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
