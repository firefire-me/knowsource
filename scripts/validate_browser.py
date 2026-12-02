"""Actual browser session controls, stale targets and external read-only access."""
import asyncio
import json
from pathlib import Path
from backend.app.tools.browser import BrowserToolManager, BrowserFillArgs


async def main():
    manager = BrowserToolManager({"browser_headless": True, "browser_base_url": "http://127.0.0.1:8000",
                                  "browser_allowed_domains": ["docs.python.org"]})
    rows = []
    context = {"approved": True, "run_id": "browser_acceptance"}
    try:
        opened = await manager.open({"url": "http://127.0.0.1:8000/demo/expense"}, context)
        assert opened.status == "succeeded", opened.error
        session_id = opened.output["session_id"]
        observed = opened.output["observation_id"]
        session = manager._sessions[session_id]
        assert session.observed_dom_version == await manager._dom_version(session)
        await manager.handoff(session_id)
        args = BrowserFillArgs(session_id=session_id, observation_id=observed,
                               target={"name": "项目", "role": "input"}, value="控制权验收")
        blocked = await manager.fill(args, context)
        assert blocked.error.code == "MANUAL_CONTROL"
        await manager.continue_session(session_id)
        blocked = await manager.fill(args, context)
        assert blocked.error.code == "STALE_OBSERVATION"
        fresh = await manager.observe(session_id, context)
        args.observation_id = fresh.output["observation_id"]
        filled = await manager.fill(args, context)
        assert filled.status == "succeeded", filled.error
        assert await session.page.get_by_label("项目", exact=True).input_value() == "控制权验收"
        rows.append({"id": "manual_control_reobserve_and_fill", "passed": True})
        old_id = filled.output["observation_id"]
        await session.page.screenshot()
        args.observation_id = old_id
        stale = await manager.fill(args, context)
        assert stale.error.code == "STALE_OBSERVATION"
        rows.append({"id": "changed_dom_stops_action", "passed": True})
        denied = await manager.open({"url": "https://example.com"}, context)
        assert denied.error.code == "BROWSER_URL_BLOCKED"
        rows.append({"id": "off_allowlist_navigation_denied", "passed": True})
        external = await manager.open({"url": "https://docs.python.org/3/library/csv.html"}, context)
        assert external.status == "succeeded", external.error
        args = BrowserFillArgs(session_id=external.output["session_id"],
                               observation_id=external.output["observation_id"],
                               target={"name": "search", "role": "input"}, value="csv")
        denied = await manager.fill(args, context)
        assert denied.error.code == "READ_ONLY_EXTERNAL"
        rows.append({"id": "real_external_docs_readonly", "passed": True,
                     "url": external.output["url"], "title": external.output["title"]})
    finally:
        await manager.close()
    report = {"mode": "real_playwright_local_and_external", "passed": len(rows), "total": len(rows), "rows": rows}
    Path(".trae/runs/browser-acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
