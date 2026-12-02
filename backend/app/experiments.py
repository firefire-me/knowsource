"""Controlled experiments share the runtime; expected outputs never enter planners."""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from .eval.runner import EvalRunner, compare_reports
from .settings import EVAL_SET_PATH, PROJECT_ROOT


def _hash_inputs(paths: list[Path]) -> str:
    digest = sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _compare_runtime_rows(rows: list[dict]) -> list[dict]:
    comparisons = []
    for baseline, candidate in (("workflow", "react"), ("react", "plan_execute"),
                                ("plan_execute", "multi_agent")):
        paired = []
        for goal in dict.fromkeys(row["goal"] for row in rows):
            left = next((r for r in rows if r["goal"] == goal and r["preset"] == baseline), None)
            right = next((r for r in rows if r["goal"] == goal and r["preset"] == candidate), None)
            if left is None or right is None:
                continue
            paired.append({
                "goal": goal, "baseline_run": left["run_id"], "candidate_run": right["run_id"],
                "statuses": [left["status"], right["status"]],
                "coverage_delta": round(right["keypoint_coverage"] - left["keypoint_coverage"], 4),
                "tool_calls_delta": right["budget"]["tool_calls"] - left["budget"]["tool_calls"],
                "active_seconds_delta": round(right["active_seconds"] - left["active_seconds"], 4),
            })
        comparisons.append({
            "baseline": baseline, "candidate": candidate, "case_count": len(paired), "rows": paired,
            "scope": "同一输入、工具数据快照与总预算；规则演示单次观测，不推断实时模型速度。",
        })
    return comparisons


class ExperimentService:
    def __init__(self, root: Path, manager: Any, offline_pipeline: Any):
        self.root = root / "experiments"
        self.root.mkdir(parents=True, exist_ok=True)
        self.manager = manager
        self.pipeline = offline_pipeline
        self.tasks: set[asyncio.Task] = set()

    def _save(self, result: dict) -> None:
        path = self.root / f"{result['experiment_id']}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)

    def get(self, experiment_id: str | None = None) -> dict:
        paths = sorted((p for p in self.root.glob("*.json") if not p.name.endswith("-runtime.json")),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if experiment_id:
            # UUID only: no caller-controlled filesystem paths.
            try:
                uuid.UUID(experiment_id)
            except ValueError:
                return {"status": "missing", "message": "实验不存在"}
            paths = [self.root / f"{experiment_id}.json"]
        if paths and paths[0].is_file():
            return json.loads(paths[0].read_text(encoding="utf-8"))
        return {"status": "empty", "rag": {}, "scenarios": [], "comparisons": []}

    async def start(self) -> dict:
        result = {
            "experiment_id": str(uuid.uuid4()), "status": "running",
            "source_mode": "replay", "planner_mode": "demo",
            "validity": "固定本地语料与规则规划；不代表实时模型或网络性能。",
            "rag": {}, "scenarios": [], "comparisons": [],
        }
        self._save(result)
        task = asyncio.create_task(self._run(result))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return result

    async def _run(self, result: dict) -> None:
        try:
            started = time.monotonic()
            runner = EvalRunner(self.pipeline)
            hybrid = await asyncio.to_thread(runner.run, "hybrid")
            bm25 = await asyncio.to_thread(runner.run, "bm25")
            result["rag"] = asdict(hybrid)
            result["rag"]["badcases"] = [asdict(c) for c in hybrid.badcases]
            result["comparisons"].append(asdict(compare_reports(bm25, hybrid)))
            all_cases = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))["cases"]
            chosen = [all_cases[0], next(c for c in all_cases if c["id"] == "vpn_troubleshoot"),
                      next(c for c in all_cases if not c["should_answer"])]
            goals = [case["question"] for case in chosen]
            result["input_fingerprint"] = sha256(json.dumps(goals, ensure_ascii=False).encode()).hexdigest()
            result["data_fingerprint"] = _hash_inputs(
                list((PROJECT_ROOT / "data/corpus").glob("*.md")) +
                [PROJECT_ROOT / "fixtures/web/tavily_replay.json", EVAL_SET_PATH])
            result["config"] = {
                "retrieval_mode": "hybrid", "planner_mode": "demo", "source_mode": "replay",
                "embedder_mode": self.pipeline.kb.embedder_mode,
                "generator_mode": self.pipeline.generator_mode,
                "case_ids": [case["id"] for case in chosen],
                "repetitions": 1, "token_cost": None,
                "coverage_definition": "标注要点在最终回答中的子串覆盖率；不用模型打分",
            }
            for case in chosen:
                goal = case["question"]
                for preset in ("workflow", "react", "plan_execute", "multi_agent"):
                    active_start = time.monotonic()
                    run = await self.manager.submit({
                        "goal": goal, "preset": preset, "planner_mode": "demo",
                        "source_mode": "replay",
                        "request_key": f"experiment:{result['experiment_id']}:{len(result['scenarios'])}",
                    })
                    deadline = time.monotonic() + 40
                    while time.monotonic() < deadline:
                        run = self.manager.repository.get_run(run["run_id"])
                        if run["status"] in {"completed", "failed", "cancelled", "waiting_input", "paused"}:
                            break
                        await asyncio.sleep(0.1)
                    if run["status"] == "running":
                        await self.manager.cancel(run["run_id"])
                        run = self.manager.repository.get_run(run["run_id"])
                        run["error"] = {"code": "EXPERIMENT_TIMEOUT", "message": "40秒内未完成"}
                    detail = self.manager.get_detail(run["run_id"])
                    if asyncio.iscoroutine(detail):
                        detail = await detail
                    answer = (run.get("result") or {}).get("answer_text", "")
                    points = case.get("key_points") or []
                    coverage = sum(point in answer for point in points) / len(points) if points else 0.0
                    result["scenarios"].append({
                        "run_id": run["run_id"], "goal": goal, "preset": preset,
                        "status": run["status"], "budget": run["budget"],
                        "evidence_count": len(detail.get("evidence", [])),
                        "answer_text": answer, "case_id": case["id"],
                        "keypoint_coverage": coverage,
                        "active_seconds": round(time.monotonic() - active_start, 4),
                        "approval_wait_included": False, "token_cost": None,
                        "error": run.get("error"),
                    })
                    self._save(result)
            result["duration_seconds"] = round(time.monotonic() - started, 3)
            result["runtime_comparisons"] = _compare_runtime_rows(result["scenarios"])
            from .eval.runtime_eval import run_runtime_evaluation
            result["runtime_acceptance"] = await run_runtime_evaluation(
                mode="offline", export_path=self.root / f"{result['experiment_id']}-runtime.json")
            result["status"] = ("completed" if all(row["status"] == "completed" for row in result["scenarios"])
                                and not result["runtime_acceptance"]["failed"]
                                else "completed_with_failures")
            self._save(result)
        except asyncio.CancelledError:
            result["status"] = "interrupted"
            self._save(result)
            raise
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = {"code": type(exc).__name__, "message": str(exc)}
            self._save(result)

    async def close(self) -> None:
        for task in tuple(self.tasks):
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
