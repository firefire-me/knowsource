"""知源 KnowSource 命令行入口。

用法：
    python -m backend.app.cli ask "出差住宿标准是多少？" [--mode hybrid]
    python -m backend.app.cli eval [--mode hybrid] [--compare bm25]
全程离线确定性运行，不访问网络、不依赖模型。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

from .eval.runner import EvalRunner, EvalReport, compare_reports
from .pipeline.rag import KnowledgeBase, RAGTrace, RAGPipeline

_RETRIEVAL_MODES = ["hybrid", "bm25", "vector", "structure"]


def _print_trace(trace: RAGTrace) -> None:
    print(f"\n问题：{trace.question}")
    print(f"意图：{trace.intent}    检索模式：{trace.retrieval_mode}    耗时：{trace.latency_ms} ms")
    if trace.added_terms:
        print(f"同义词扩展：{', '.join(trace.added_terms)}")
    if trace.prf_terms:
        print(f"PRF 扩展词：{', '.join(trace.prf_terms)}")

    funnel = " | ".join(
        f"{route}={len(hits)}" for route, hits in trace.route_hits.items()
    )
    print(f"三路召回：{funnel}")
    if trace.rrf_ranking:
        print(f"RRF 融合候选：{len(trace.rrf_ranking)} → rerank 保留 {len(trace.reranked)}")

    verdict = "拒答" if trace.rejected else "通过"
    print(
        f"top1 分数：{trace.top_score}（阈值 {trace.threshold}）→ 闸门【{verdict}】"
        + (f"，原因 {trace.reject_reason}" if trace.rejected else "")
    )

    print(f"\n回答：{trace.answer_text}")
    if trace.citations:
        print("引用溯源：")
        for cite in trace.citations:
            print(f"  [{cite['index']}] {cite['heading_path']}")
            print(f"      {cite['evidence']}")
    if trace.missing_claims:
        print(f"未通过断言的 claim：{', '.join(trace.missing_claims)}")
    print("-" * 72)


def _print_report(report: EvalReport) -> None:
    print("=" * 72)
    print(f"评测报告 · 检索模式 {report.retrieval_mode} · 共 {report.case_count} 题"
          f"（应答 {report.answerable_count} / 拒答 {report.case_count - report.answerable_count}）")

    print("\n【检索质量 · parent 小节级，仅应答題】")
    hit = "  ".join(f"Hit@{k}={v:.3f}" for k, v in report.hit_at_k.items())
    ndcg = "  ".join(f"nDCG@{k}={v:.3f}" for k, v in report.ndcg_at_k.items())
    print(f"  {hit}")
    print(f"  {ndcg}")
    print(f"  MRR={report.mrr:.3f}")
    cov = report.avg_keypoint_coverage
    print(f"  答案要点平均覆盖率={cov:.3f}" if cov is not None else "  答案要点平均覆盖率=N/A")

    cm = report.confusion
    print("\n【闸门质量 · 混淆矩阵（正类=应答）】")
    print(f"  TP={cm['tp']}  TN={cm['tn']}  FP(幻觉放行)={cm['fp']}  FN(过度保守)={cm['fn']}")
    print(f"  准确率={report.gate_accuracy:.3f}  精确率={cm['precision']:.3f}"
          f"  召回率={cm['recall']:.3f}  F1={cm['f1']:.3f}")

    print("\n【badcase 四分类归因】")
    counts = report.attribution_counts
    if not report.badcases:
        print("  无 badcase")
    else:
        print(f"  retrieval_miss={counts['retrieval_miss']}  rank_failure={counts['rank_failure']}"
              f"  generation_gap={counts['generation_gap']}  guardrail_error={counts['guardrail_error']}")
        for case in report.badcases:
            print(f"  - [{case.attribution}] {case.id}：{case.question}")

    bt = report.best_threshold
    print("\n【拒答阈值扫描】")
    print(f"  当前阈值={report.current_threshold}  数据最优阈值={bt.threshold}"
          f"（该点 F1={bt.f1:.3f} 准确率={bt.accuracy:.3f}）")
    print("  关键阈值点：")
    for point in report.threshold_curve:
        if point.threshold in (0.10, 0.13, 0.14, 0.20):
            print(f"    t={point.threshold:<5} 准确率={point.accuracy:.3f} F1={point.f1:.3f}"
                  f"  FP={point.fp} FN={point.fn}")
    print("=" * 72)


def _run_eval(pipeline: RAGPipeline, mode: str, compare: str | None) -> int:
    runner = EvalRunner(pipeline)
    report = runner.run(mode)
    _print_report(report)

    if compare:
        other = runner.run(compare)
        diff = compare_reports(report, other)
        print(f"\n【A/B 对照】{compare} 相对 {mode} 的指标变化（正值=更优）：")
        for name, delta in diff.metric_deltas.items():
            print(f"  {name:<24}{delta:+.4f}")
        if diff.flipped:
            print(f"  判定/归因翻转 {len(diff.flipped)} 题：")
            for item in diff.flipped:
                print(f"    - {item['id']}：{item[mode + '_attribution']} → "
                      f"{item[compare + '_attribution']}")
        else:
            print("  无逐题判定翻转")

    # 退出码只反映闸门判定（与 M1 行为一致）；生成类 badcase 在报告中列出但不判失败
    return 0 if report.gate_accuracy == 1.0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="knowsource", description="知源 KnowSource 离线 RAG 内核")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="提问并查看完整检索轨迹")
    ask.add_argument("question", help="自然语言问题")
    ask.add_argument("--mode", default="hybrid", choices=_RETRIEVAL_MODES)

    eval_parser = sub.add_parser("eval", help="运行评测体系：检索/生成/闸门指标、badcase 归因、阈值扫描")
    eval_parser.add_argument("--mode", default="hybrid", choices=_RETRIEVAL_MODES,
                             help="主评测检索模式")
    eval_parser.add_argument("--compare", default=None, choices=_RETRIEVAL_MODES,
                             help="对照模式，输出 A/B 指标 diff 与逐题翻转")
    runtime_parser = sub.add_parser("runtime-eval", help="运行十二个离线故障场景并导出实际验收报告")
    runtime_parser.add_argument("--output", type=Path, default=Path(".trae/runs/runtime-evaluation.json"))
    runtime_parser.add_argument("--case", action="append", dest="case_ids")
    run_parser = sub.add_parser("run", help="通过已启动服务创建任务")
    run_parser.add_argument("goal")
    run_parser.add_argument("--preset", choices=["workflow", "react", "plan_execute", "multi_agent"], default="react")
    run_parser.add_argument("--scenario")
    run_parser.add_argument("--planner", choices=["demo", "llm"], default="demo")
    run_parser.add_argument("--source", choices=["replay", "live"], default="replay")
    run_parser.add_argument("--request-key", default=None)
    resume_parser = sub.add_parser("resume", help="核对恢复条件后续跑已有任务")
    resume_parser.add_argument("run_id")
    experiment_parser = sub.add_parser("experiment", help="启动实验或读取已有实验报告")
    experiment_parser.add_argument("--id", default=None)
    experiment_parser.add_argument("--output", type=Path)
    for http_parser in (run_parser, resume_parser, experiment_parser):
        http_parser.add_argument("--base-url", default="http://127.0.0.1:8000")

    args = parser.parse_args(argv)
    if args.command in {"run", "resume", "experiment"}:
        import httpx
        base = args.base_url.rstrip("/")
        try:
            with httpx.Client(timeout=20) as client:
                if args.command == "run":
                    response = client.post(base + "/api/runs", json={
                        "goal": args.goal, "preset": args.preset, "scenario_id": args.scenario,
                        "planner_mode": args.planner, "source_mode": args.source,
                        "request_key": args.request_key or "cli:" + uuid4().hex})
                elif args.command == "resume":
                    response = client.post(base + f"/api/runs/{args.run_id}/resume", json={})
                else:
                    response = (client.get(base + f"/api/experiments/{args.id}")
                                if args.id else client.post(base + "/api/experiments"))
                response.raise_for_status()
                result = response.json()
        except httpx.HTTPError as exc:
            print(f"服务请求失败：{exc}", file=sys.stderr)
            return 1
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        if args.command == "experiment" and args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        print(rendered)
        return 0
    if args.command == "runtime-eval":
        from .eval.runtime_eval import run_runtime_evaluation
        result = asyncio.run(run_runtime_evaluation(mode="offline", case_ids=args.case_ids,
                                                    export_path=args.output))
        print(json.dumps({"total": result["total"], "passed": result["passed"],
                          "failed": result["failed"], "output": str(args.output)}, ensure_ascii=False))
        return 0 if result["failed"] == 0 else 1
    if os.getenv("KNOWSOURCE_OFFLINE", "").lower() in {"true", "1", "yes"}:
        from .llm.config import ChatConfig, LLMConfig, SiliconFlowConfig
        cfg = LLMConfig(SiliconFlowConfig(api_key=""), ChatConfig(api_key=""))
        pipeline = RAGPipeline(KnowledgeBase.build(llm_config=cfg), llm_config=cfg)
    else:
        pipeline = RAGPipeline(KnowledgeBase.build())

    if args.command == "ask":
        _print_trace(pipeline.answer(args.question, retrieval_mode=args.mode))
        return 0
    return _run_eval(pipeline, args.mode, args.compare)


if __name__ == "__main__":
    sys.exit(main())
