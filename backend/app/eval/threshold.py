"""拒答阈值扫描：用数据权衡「幻觉放行」与「过度保守」。

对每个候选阈值重算闸门判定（score < 阈值即拒答），输出整条权衡曲线，
替代凭单点经验拍阈值；最优阈值按 F1 → 准确率 → 更小阈值的确定性顺序裁决。
"""
from __future__ import annotations

from dataclasses import dataclass

from .metrics import ConfusionMatrix, confusion_matrix


@dataclass(frozen=True)
class ThresholdPoint:
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    tp: int
    tn: int
    fp: int
    fn: int


def scan_thresholds(
    score_pairs: list[tuple[float, bool]],
    thresholds: list[float],
) -> list[ThresholdPoint]:
    """score_pairs 为每题 (top_score, should_answer)。"""
    points: list[ThresholdPoint] = []
    for threshold in thresholds:
        pairs = [
            (should, score >= threshold) for score, should in score_pairs
        ]
        cm: ConfusionMatrix = confusion_matrix(pairs)
        points.append(
            ThresholdPoint(
                threshold=round(threshold, 4),
                accuracy=cm.accuracy,
                precision=cm.precision,
                recall=cm.recall,
                f1=cm.f1,
                tp=cm.tp,
                tn=cm.tn,
                fp=cm.fp,
                fn=cm.fn,
            )
        )
    return points


def best_threshold(points: list[ThresholdPoint]) -> ThresholdPoint:
    """F1 最高优先，其次准确率，再其次取更小阈值（偏向减少过度保守）。"""
    return min(points, key=lambda p: (-p.f1, -p.accuracy, p.threshold))
