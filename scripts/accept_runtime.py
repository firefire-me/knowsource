#!/usr/bin/env python3
"""Run KnowSource M7 runtime acceptance.

Examples:
  python scripts/accept_runtime.py --mode offline --export .trae/runs/runtime-acceptance.json
  python scripts/accept_runtime.py --mode http --base-url http://127.0.0.1:8000 --actual-browser
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.eval.runtime_eval import run_runtime_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KnowSource runtime acceptance evaluator")
    parser.add_argument("--mode", choices=["offline", "http"], default="offline", help="offline uses deterministic fake gateway; http uses a running local API server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="HTTP API root for --mode http")
    parser.add_argument("--case", action="append", dest="cases", help="Run one case id; repeat for multiple")
    parser.add_argument("--dataset", help="Override runtime eval set JSON path")
    parser.add_argument("--export", help="Write JSON report to this path")
    parser.add_argument("--root-dir", help="Offline SQLite/artifact root; defaults to a temporary directory")
    parser.add_argument("--timeout", type=float, default=900.0, help="Total timeout budget in seconds")
    parser.add_argument("--actual-docker", action="store_true", help="Mark HTTP run as intended to validate real Docker-backed python_execute")
    parser.add_argument("--actual-browser", action="store_true", help="Mark HTTP run as intended to validate real browser tools")
    return parser.parse_args()


async def main() -> int:
    args = parse_args()
    result = await run_runtime_evaluation(
        case_ids=args.cases,
        dataset_path=args.dataset,
        export_path=args.export,
        mode=args.mode,
        base_url=args.base_url,
        root_dir=args.root_dir,
        timeout_seconds=args.timeout,
        include_actual_docker=args.actual_docker,
        include_actual_browser=args.actual_browser,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
