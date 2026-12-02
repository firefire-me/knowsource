"""评测编排：跑全量用例 → 逐题指标与归因 → 聚合报告 → A/B 对照。

复用线上同一条 RAGPipeline，评测与真实请求走完全相同的代码路径，
保证指标反映真实表现而非另起一套「评测专用」逻辑。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..pipeline.rag import RAGPipeline, RAGTrace
from ..settings import EVAL_SET_PATH, SETTINGS, Settings
from . import metrics
from .attribution import (
    ALL_CATEGORIES,
    OK,
    CaseSignals,
    attribute,
)
from .ground_truth import (
    ranked_parent_ids,
    recalled_parent_set,
    resolve_expected_parents,
)
from .threshold import ThresholdPoint, best_threshold, scan_thresholds


@dataclass
class CaseReport:
    id: str
    category: str
    question: str
    should_answer: bool
    rejected: bool
    gate_correct: bool
    top_score: float
    relevant_parents: list[str]
    ranked_parents: list[str]
    hit_at_k: dict[int, float]
    reciprocal_rank: float
    ndcg_at_k: dict[int, float]
    keypoint_coverage: float | None
    attribution: str
    reject_reason: str


@dataclass
class EvalReport:
    retrieval_mode: str
    case_count: int
    answerable_count: int
    hit_at_k: dict[int, float]
    mrr: float
    ndcg_at_k: dict[int, float]
    avg_keypoint_coverage: float | None
    gate_accuracy: float
    confusion: dict[str, int]
    attribution_counts: dict[str, int]
    cases: list[CaseReport] = field(repr=False)
    threshold_curve: list[ThresholdPoint] = field(repr=False)
    best_threshold: ThresholdPoint = field(repr=False)
    current_threshold: float = 0.0

    @property
    def badcases(self) -> list[CaseReport]:
        return [c for c in self.cases if c.attribution != OK]


def _threshold_list(settings: Settings) -> list[float]:
    cfg = settings.eval
    count = int(
        round((cfg.threshold_scan_max - cfg.threshold_scan_min) / cfg.threshold_scan_step)
    ) + 1
    return [
        round(cfg.threshold_scan_min + i * cfg.threshold_scan_step, 2)
        for i in range(count)
    ]


class EvalRunner:
    def __init__(self, pipeline: RAGPipeline, settings: Settings = SETTINGS) -> None:
        self.pipeline = pipeline
        self.settings = settings
        self._parents = pipeline.kb.parents

    def _eval_case(self, case: dict, mode: str) -> tuple[CaseReport, float, bool]:
        trace: RAGTrace = self.pipeline.answer(case["question"], retrieval_mode=mode)
        should = bool(case["should_answer"])
        relevant = resolve_expected_parents(case.get("expected_locations", []), self._parents)
        ranked = ranked_parent_ids([item["chunk_id"] for item in trace.reranked])
        recalled = recalled_parent_set(trace.route_hits)
        coverage = metrics.keypoint_coverage(trace.answer_text, case.get("key_points", []))

        k_values = self.settings.eval.hit_k_values
        case_report = CaseReport(
            id=case["id"],
            category=case["category"],
            question=case["question"],
            should_answer=should,
            rejected=trace.rejected,
            gate_correct=should == (not trace.rejected),
            top_score=trace.top_score,
            relevant_parents=sorted(relevant),
            ranked_parents=ranked,
            hit_at_k={k: metrics.hit_at_k(ranked, relevant, k) for k in k_values},
            reciprocal_rank=metrics.reciprocal_rank(ranked, relevant),
            ndcg_at_k={k: metrics.ndcg_at_k(ranked, relevant, k) for k in k_values},
            keypoint_coverage=coverage,
            attribution=OK,  # 下方统一归因
            reject_reason=trace.reject_reason,
        )

        signals = CaseSignals(
            should_answer=should,
            rejected=trace.rejected,
            relevant_parents=frozenset(relevant),
            recalled_parents=frozenset(recalled),
            keypoint_coverage=coverage,
            generation_gap_below=self.settings.eval.generation_gap_below,
        )
        case_report.attribution = attribute(signals)
        return case_report, trace.top_score, should

    def run(self, retrieval_mode: str = "hybrid") -> EvalReport:
        suite = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))["cases"]

        case_reports: list[CaseReport] = []
        score_pairs: list[tuple[float, bool]] = []
        for case in suite:
            report, top_score, should = self._eval_case(case, retrieval_mode)
            case_reports.append(report)
            score_pairs.append((top_score, should))

        answerable = [c for c in case_reports if c.should_answer]
        k_values = self.settings.eval.hit_k_values

        def avg(items: list[float]) -> float:
            return sum(items) / len(items) if items else 0.0

        hit = {k: avg([c.hit_at_k[k] for c in answerable]) for k in k_values}
        ndcg = {k: avg([c.ndcg_at_k[k] for c in answerable]) for k in k_values}
        mrr = avg([c.reciprocal_rank for c in answerable])
        coverages = [c.keypoint_coverage for c in answerable if c.keypoint_coverage is not None]
        avg_cov = avg(coverages) if coverages else None

        cm = metrics.confusion_matrix(
            [(c.should_answer, not c.rejected) for c in case_reports]
        )
        attribution_counts = {cat: 0 for cat in ALL_CATEGORIES}
        for c in case_reports:
            if c.attribution != OK:
                attribution_counts[c.attribution] += 1

        curve = scan_thresholds(score_pairs, _threshold_list(self.settings))
        return EvalReport(
            retrieval_mode=retrieval_mode,
            case_count=len(case_reports),
            answerable_count=len(answerable),
            hit_at_k=hit,
            mrr=mrr,
            ndcg_at_k=ndcg,
            avg_keypoint_coverage=avg_cov,
            gate_accuracy=cm.accuracy,
            confusion={
                "tp": cm.tp,
                "tn": cm.tn,
                "fp": cm.fp,
                "fn": cm.fn,
                "precision": round(cm.precision, 4),
                "recall": round(cm.recall, 4),
                "f1": round(cm.f1, 4),
            },
            attribution_counts=attribution_counts,
            cases=case_reports,
            threshold_curve=curve,
            best_threshold=best_threshold(curve),
            current_threshold=self.settings.guardrail.reject_threshold,
        )


@dataclass(frozen=True)
class ReportDiff:
    mode_a: str
    mode_b: str
    metric_deltas: dict[str, float]
    flipped: list[dict]


def compare_reports(a: EvalReport, b: EvalReport) -> ReportDiff:
    """两份报告的逐指标 delta（b - a）与闸门判定翻转的题。"""
    deltas: dict[str, float] = {}
    deltas["gate_accuracy"] = round(b.gate_accuracy - a.gate_accuracy, 4)
    deltas["mrr"] = round(b.mrr - a.mrr, 4)
    for k in a.hit_at_k:
        deltas[f"hit@{k}"] = round(b.hit_at_k[k] - a.hit_at_k[k], 4)
        deltas[f"ndcg@{k}"] = round(b.ndcg_at_k[k] - a.ndcg_at_k[k], 4)
    if a.avg_keypoint_coverage is not None and b.avg_keypoint_coverage is not None:
        deltas["avg_keypoint_coverage"] = round(
            b.avg_keypoint_coverage - a.avg_keypoint_coverage, 4
        )

    by_id_a = {c.id: c for c in a.cases}
    flipped = []
    for cb in b.cases:
        ca = by_id_a[cb.id]
        if ca.gate_correct != cb.gate_correct or ca.attribution != cb.attribution:
            flipped.append(
                {
                    "id": cb.id,
                    "question": cb.question,
                    f"{a.retrieval_mode}_attribution": ca.attribution,
                    f"{b.retrieval_mode}_attribution": cb.attribution,
                }
            )
    return ReportDiff(
        mode_a=a.retrieval_mode, mode_b=b.retrieval_mode,
        metric_deltas=deltas, flipped=flipped,
    )
