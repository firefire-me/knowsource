"""生成 README 用的工作台界面截图。

前置条件：后端已在本地启动（KNOWSOURCE_OFFLINE=true python -m uvicorn backend.app.api:app），
且前端已执行 npm run build，由 FastAPI 同端口托管。

用法：
    python scripts/capture_screenshots.py
    python scripts/capture_screenshots.py --base-url http://127.0.0.1:8000 --output docs/screenshots
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

VIEWPORT = {"width": 1440, "height": 900}


def _launch(p):
    """优先使用 Playwright 自带 Chromium；未下载时回退到系统 Edge/Chrome。"""
    try:
        return p.chromium.launch(headless=True)
    except Exception:
        for channel in ("msedge", "chrome"):
            try:
                return p.chromium.launch(headless=True, channel=channel)
            except Exception:
                continue
        raise


def capture(base_url: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = _launch(p)
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=2, locale="zh-CN")

        # 1. 知识检索：真实提问并展开检索漏斗
        page.goto(f"{base_url}/knowledge", wait_until="networkidle")
        page.get_by_label("知识库问题").fill("一线城市住宿标准是多少？")
        page.get_by_role("button", name="提问").click()
        page.wait_for_selector("text=回答", timeout=30000)
        page.wait_for_load_state("networkidle")
        funnel = page.get_by_role("button", name="查看检索过程")
        if funnel.count():
            funnel.first.click()
            page.wait_for_timeout(800)
        page.screenshot(path=str(output_dir / "knowledge.png"), full_page=True)

        # 2. 任务工作台：四种 Agent 引擎与规划器选择
        page.goto(f"{base_url}/tasks", wait_until="networkidle")
        page.wait_for_timeout(600)
        page.screenshot(path=str(output_dir / "tasks.png"), full_page=True)

        # 3. 创建一次规则演示任务并进入运行详情（轨迹、证据、审批）
        page.get_by_role("button", name="创建并进入运行").click()
        page.wait_for_url("**/runs/*", timeout=30000)
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(1200)
        page.screenshot(path=str(output_dir / "run-detail.png"), full_page=True)

        # 4. 离线评测：触发评测后展示指标卡与逐题判定表
        page.goto(f"{base_url}/experiments", wait_until="networkidle")
        page.get_by_role("button", name="运行评测").click()
        page.wait_for_selector("text=闸门判定准确率", timeout=30000)
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(800)
        page.screenshot(path=str(output_dir / "experiments.png"), full_page=True)

        browser.close()
    print(f"screenshots saved to {output_dir} at {time.strftime('%Y-%m-%d %H:%M:%S')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture KnowSource workbench screenshots")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", default="docs/screenshots", type=Path)
    args = parser.parse_args()
    capture(args.base_url.rstrip("/"), args.output)


if __name__ == "__main__":
    main()
