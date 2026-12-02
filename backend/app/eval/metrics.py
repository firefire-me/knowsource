"""确定性评测指标：全部为纯函数，同一输入永远同一输出，不依赖模型。

检索指标（Hit@k / MRR / nDCG@k）在 parent 小节级、二元相关性下计算；
生成指标用 key_points 子串覆盖度衡量答案完整性；闸门质量用混淆矩阵。
"""
from __future__ import annotations

import math
from dataclasses import dataclass


# ---------- 检索质量：排名指标 ----------

def hit_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """top-k 内是否命中任一相关 parent，命中记 1，否则 0。"""
    if not relevant:
        return 0.0
    return 1.0 if any(pid in relevant for pid in ranked[:k]) else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    """第一个相关 parent 的排名倒数；无命中返回 0。"""
    for index, pid in enumerate(ranked, start=1):
        if pid in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """二元相关性下的归一化折损累计增益。"""
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(index + 1)
        for index, pid in enumerate(ranked[:k], start=1)
        if pid in relevant
    )
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ---------- 生成质量：要点覆盖 ----------

def keypoint_coverage(answer_text: str, key_points: list[str]) -> float | None:
    """答案覆盖的 key_points 比例。

    子串匹配，确定性可复现；无 key_points（拒答题）返回 None 表示不适用。
    """
    if not key_points:
        return None
    hit = sum(1 for point in key_points if point in answer_text)
    return hit / len(key_points)


# ---------- 闸门质量：混淆矩阵（以「应答」为正类） ----------

@dataclass(frozen=True)
class ConfusionMatrix:
    tp: int          # 该答且答
    tn: int          # 该拒且拒
    fp: int          # 该拒却答（幻觉放行，最严重）
    fn: int          # 该答却拒（过度保守）

    @property
    def total(self) -> int:
        return self.tp + self.tn + self.fp + self.fn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def confusion_matrix(pairs: list[tuple[bool, bool]]) -> ConfusionMatrix:
    """pairs 为 (should_answer, predicted_answer)，predicted_answer = 未被拒答。"""
    tp = tn = fp = fn = 0
    for should, predicted in pairs:
        if should and predicted:
            tp += 1
        elif should and not predicted:
            fn += 1
        elif not should and predicted:
            fp += 1
        else:
            tn += 1
    return ConfusionMatrix(tp=tp, tn=tn, fp=fp, fn=fn)
