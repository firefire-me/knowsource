"""Exercise the actual HTTP, Docker, browser and rendered workbench together."""
import argparse
import asyncio
import json
import time
from pathlib import Path
from uuid import uuid4

import httpx
from playwright.async_api import async_playwright

from backend.app.demo.task_inputs import TRIP_CODE


async def main(base_url: str, output: Path, existing_run_id: str | None = None,
               scenario: str = "browser-expense-submit", screenshots_enabled: bool = True):
    output.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(base_url=base_url, timeout=20) as client:
        if existing_run_id:
            run_id = existing_run_id
        else:
            response = await client.post("/api/runs", json={
                "goal": "读取虚构行程 CSV，按公司制度计算并提交本地差旅申请",
                "request_key": f"acceptance:{uuid4().hex}",
                "scenario_id": scenario, "preset": "plan_execute",
                "planner_mode": "demo", "source_mode": "replay",
            })
            response.raise_for_status()
            run_id = response.json()["run_id"]
        print(json.dumps({"run_id": run_id}), flush=True)
        approvals = set()
        reconciled = False
        deadline = time.monotonic() + 150
        while time.monotonic() < deadline:
            response = await client.get(f"/api/runs/{run_id}")
            response.raise_for_status()
            run = response.json()
            if run.get("reconciliation_required"):
                call = next(c for c in run["tool_calls"] if c["status"] == "unknown_effect")
                assert scenario == "unknown-effect-reconcile"
                blocked = await client.post(f"/api/runs/{run_id}/resume", json={})
                assert blocked.status_code == 409
                decision = await client.post(f"/api/runs/{run_id}/reconcile",
                                             json={"call_key": call["call_key"], "resolution": "confirmed"})
                decision.raise_for_status()
                continued = await client.post(f"/api/runs/{run_id}/resume", json={})
                continued.raise_for_status()
                reconciled = True
                continue
            if run["status"] in {"completed", "failed", "cancelled"}:
                break
            for approval in run.get("approvals", []):
                if approval["status"] != "pending" or approval["approval_id"] in approvals:
                    continue
                if approval["tool_name"] == "python_execute":
                    assert approval["arguments"]["code"] == TRIP_CODE
                else:
                    assert approval["tool_name"] in {"browser_fill", "browser_click"}
                decision = await client.post(f"/api/approvals/{approval['approval_id']}",
                    json={"decision": "approve", "expected_version": approval["version"],
                          "note": "虚构业务端到端验收"})
                decision.raise_for_status()
                approvals.add(approval["approval_id"])
                print(json.dumps({"approved": approval["tool_name"], "step": approval.get("step_id")}), flush=True)
            await asyncio.sleep(.15)
        else:
            raise AssertionError(f"Run exceeded acceptance deadline: {run_id}")
        (output / "end-to-end-run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2))
        assert run["status"] == "completed", run.get("error")
        assert len(run.get("checkpoints", [])) > 0, "No actual SQLite graph checkpoints"
        assert any(c["tool_name"] == "browser_fill" and c["status"] == "succeeded" for c in run["tool_calls"])
        assert any(c["tool_name"] == "browser_click" and c["status"] == "succeeded" for c in run["tool_calls"])
        assert len([c for c in run["tool_calls"] if c["tool_name"] == "browser_click"]) == 1
        if scenario == "unknown-effect-reconcile":
            assert reconciled
        records = (await client.get("/api/demo/expenses")).json()["items"]
        key_call = next(c for c in run["tool_calls"]
                        if c["tool_name"] == "browser_fill"
                        and c["arguments"]["target"]["name"] == "申请识别码")
        submission_key = key_call["arguments"]["value"]
        assert len([record for record in records if record["amount_fen"] == 7300
                    and record["submission_key"] == submission_key]) == 1, records
        cursor = (await client.get(f"/api/runs/{run_id}/events")).json()[-1]["seq"]
        stream = await client.get(f"/api/runs/{run_id}/stream", headers={"Last-Event-ID": str(cursor)})
        assert "data: " not in stream.text, "SSE replay repeated an already consumed event"
    checks = []
    screenshots = output / "screenshots"
    screenshots.mkdir(exist_ok=True)
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(channel="chrome", headless=True)
        except Exception:
            browser = await playwright.chromium.launch(headless=True)
        for width, height, label in (((1366, 900, "desktop"), (390, 844, "mobile"))
                                      if screenshots_enabled else ()):
            page = await browser.new_page(viewport={"width": width, "height": height})
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            for path in ("/tasks", f"/runs/{run_id}", "/knowledge", "/research", "/tools", "/experiments"):
                await page.goto(base_url + path, wait_until="networkidle")
                await page.locator(".page-head h2").wait_for()
                title = await page.locator(".page-head h2").inner_text()
                if path == "/knowledge":
                    await page.get_by_placeholder("输入企业知识库问题，例如：出差住宿标准是多少？").fill("晚上加班到很晚才回家，打车的钱公司能报吗？")
                    await page.get_by_role("button", name="提问", exact=True).click()
                    await page.locator(".result-anchor").wait_for()
                    assert "已命中依据" in await page.locator(".result-anchor").inner_text()
                if path.startswith("/runs"):
                    await page.get_by_role("button", name="计划与子 Agent").click()
                    await page.locator(".plan-step").first.wait_for()
                    await page.get_by_role("button", name="执行产物与截图").click()
                overflow = await page.evaluate("document.documentElement.scrollWidth > innerWidth")
                name = ("run" if path.startswith("/runs") else path.strip("/")) + "-" + label
                await page.screenshot(path=str(screenshots / f"{name}.png"), full_page=True)
                checks.append({"page": path, "viewport": label, "title": title,
                               "overflow": overflow, "passed": bool(title) and not overflow and not errors,
                               "errors": list(errors)})
            await page.close()
        await browser.close()
    report = {"mode": "real_http_docker_browser", "run_id": run_id,
              "scenario": scenario, "reconciled": reconciled, "approvals": len(approvals), "ui": checks}
    (output / "workbench-acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if all(check["passed"] for check in checks) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path(".trae/runs"))
    parser.add_argument("--run-id", default=None, help="Continue inspection of an existing acceptance run")
    parser.add_argument("--scenario", default="browser-expense-submit",
                        choices=["browser-expense-submit", "unknown-effect-reconcile"])
    parser.add_argument("--skip-screenshots", action="store_true")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.base_url.rstrip("/"), args.output, args.run_id,
                                     args.scenario, not args.skip_screenshots)))
