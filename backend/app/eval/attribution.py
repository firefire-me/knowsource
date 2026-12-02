"""badcase 四分类归因：用固定决策树把每个失败定位到唯一责任环节。

类别语义：
- retrieval_miss   期望小节连三路召回并集都没进，问题在召回
- rank_failure     召回到了，但 rerank 后没排进最终父块/被阈值拦下，问题在排序
- generation_gap   检索与闸门都正常，但答案没覆盖全 key_points，问题在生成
- guardrail_error  拒答题被放行（幻觉），问题在闸门
决策树按「召回 → 排序 → 生成 → 闸门」的链路顺序判定，避免一题多归因。
"""
from __future__ import annotations

from dataclasses import dataclass

OK = "ok"
RETRIEVAL_MISS = "retrieval_miss"
RANK_FAILURE = "rank_failure"
GENERATION_GAP = "generation_gap"
GUARDRAIL_ERROR = "guardrail_error"

ALL_CATEGORIES = (
    RETRIEVAL_MISS,
    RANK_FAILURE,
    GENERATION_GAP,
    GUARDRAIL_ERROR,
)


@dataclass(frozen=True)
class CaseSignals:
    """单题归因所需的全部确定性信号。"""

    should_answer: bool
    rejected: bool
    relevant_parents: frozenset[str]
    recalled_parents: frozenset[str]   # 三路召回并集
    keypoint_coverage: float | None    # 拒答题为 None
    generation_gap_below: float


def attribute(signals: CaseSignals) -> str:
    # 拒答题：只可能是正确拦截或闸门误放行
    if not signals.should_answer:
        return OK if signals.rejected else GUARDRAIL_ERROR

    # 应答題却被拒：先查期望小节是否被召回过
    if signals.rejected:
        if signals.relevant_parents.isdisjoint(signals.recalled_parents):
            return RETRIEVAL_MISS
        return RANK_FAILURE

    # 应答且放行：检索与闸门通过，检验答案要点完整性
    coverage = signals.keypoint_coverage
    if coverage is not None and coverage < signals.generation_gap_below:
        return GENERATION_GAP
    return OK
