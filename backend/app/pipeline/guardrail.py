"""忠实度双闸门：检索阈值闸门 + 引用包含性断言。

- 阈值闸门：rerank top1 低于阈值即拒答，并暴露与阈值的差距
- 断言闸门：答案中的数值/字母/中文数词必须能在被引父块原文找到，
  找不到视为无依据 claim，离线模式理论恒过，在线模式用于拦截 LLM 编造
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..settings import GuardrailConfig
from .generator import GeneratedAnswer

_ARABIC = re.compile(r"\d+(?:\.\d+)?")
_EN_TERM = re.compile(r"[A-Za-z]+")
_CN_NUMERAL = re.compile(r"[零一二三四五六七八九十百千万亿]+")


@dataclass(frozen=True)
class GuardrailDecision:
    passed: bool
    reason: str                       # ok | below_threshold | unsupported_claims | no_evidence
    top_score: float
    threshold: float
    missing_claims: tuple[str, ...]


def extract_claims(text: str) -> list[str]:
    """提取可核验的事实 claim：阿拉伯数字、英文术语、中文数词短语。

    引用角标 [1] 是生成器附加的格式而非事实，必须先剥离，
    否则角标数字会被误当成无法在原文找到的 unsupported claim。
    """
    fact_text = re.sub(r"\[\d+\]", "", text)
    claims = _ARABIC.findall(fact_text) + _EN_TERM.findall(fact_text)
    claims += [m for m in _CN_NUMERAL.findall(fact_text) if len(m) >= 1]
    # 去重保序
    return list(dict.fromkeys(claims))


class Guardrail:
    def __init__(self, config: GuardrailConfig) -> None:
        self.config = config

    def check(
        self,
        top_score: float,
        answer: GeneratedAnswer,
        cited_texts: list[str],
    ) -> GuardrailDecision:
        if top_score < self.config.reject_threshold:
            return GuardrailDecision(
                passed=False,
                reason="below_threshold",
                top_score=top_score,
                threshold=self.config.reject_threshold,
                missing_claims=(),
            )

        if not answer.citations:
            return GuardrailDecision(
                passed=False,
                reason="no_evidence",
                top_score=top_score,
                threshold=self.config.reject_threshold,
                missing_claims=(),
            )

        joined_context = "\n".join(cited_texts)
        missing = tuple(
            claim for claim in extract_claims(answer.text) if claim not in joined_context
        )
        if missing:
            return GuardrailDecision(
                passed=False,
                reason="unsupported_claims",
                top_score=top_score,
                threshold=self.config.reject_threshold,
                missing_claims=missing,
            )

        return GuardrailDecision(
            passed=True,
            reason="ok",
            top_score=top_score,
            threshold=self.config.reject_threshold,
            missing_claims=(),
        )
