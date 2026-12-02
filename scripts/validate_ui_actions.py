"""Create a tool task and approve all actions through the actual workbench UI."""
import asyncio
import json
import time
from pathlib import Path
import httpx
from playwright.async_api import async_playwright


async def main():
    root = Path(".trae/runs/ui-actions")
    root.mkdir(parents=True, exist_ok=True)
    errors = []
    async with async_playwright() as playwright, httpx.AsyncClient(timeout=20) as client:
        try:
            browser = await playwright.chromium.launch(channel="chrome", headless=True)
        except Exception:
            browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1366, "height": 900})
        page.on("pageerror", lambda error: errors.append(str(error)))
        await page.goto("http://127.0.0.1:8000/tools", wait_until="networkidle")
        await page.get_by_role("button", name="新建工具任务", exact=True).click()
        await page.wait_for_url("**/runs/**")
        run_id = page.url.rsplit("/", 1)[-1]
        approved = set()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            run = (await client.get(f"http://127.0.0.1:8000/api/runs/{run_id}")).json()
            if run["status"] in {"completed", "failed", "cancelled"}:
                break
            pending = [a for a in run["approvals"] if a["status"] == "pending"
                       and a["approval_id"] not in approved]
            if pending:
                head = page.get_by_role("button", name="人工审批")
                if await head.get_attribute("aria-expanded") != "true":
                    await head.click()
                card = page.locator(".timeline-item").filter(
                    has=page.get_by_role("button", name="批准", exact=True))
                await card.get_by_role("button", name="批准", exact=True).wait_for()
                async with page.expect_response(lambda r: "/api/approvals/" in r.url and r.request.method == "POST") as response:
                    await card.get_by_role("button", name="批准", exact=True).click()
                assert (await response.value).ok
                approved.add(pending[0]["approval_id"])
            await asyncio.sleep(.1)
        else:
            raise AssertionError("UI task deadline exceeded")
        assert run["status"] == "completed", run.get("error")
        assert len(approved) == 7
        answer = run["result"]["answer_text"]
        assert "73.00" in answer and "申请编号" in answer
        await page.get_by_role("button", name="刷新", exact=True).click()
        await page.locator(".answer-text").filter(has_text="73.00").wait_for()
        overflow = await page.evaluate("document.documentElement.scrollWidth > innerWidth")
        assert not overflow and not errors
        await page.screenshot(path=str(root / "completed-desktop.png"), full_page=True)
        await page.set_viewport_size({"width": 390, "height": 844})
        assert not await page.evaluate("document.documentElement.scrollWidth > innerWidth")
        await page.screenshot(path=str(root / "completed-mobile.png"), full_page=True)
        report = {"mode": "actual_ui_creation_and_seven_approvals", "run_id": run_id,
                  "approvals": len(approved), "answer_text": answer, "passed": True, "errors": errors}
        (root / "acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps(report, ensure_ascii=False))
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
