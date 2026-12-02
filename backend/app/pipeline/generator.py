"""抽取式生成器（离线默认）。

不做自由发挥，只从命中父块中挑出与问题词项覆盖度最高的原句，
按原文顺序组装并绑定引用角标，因此离线回答天然不会产生幻觉。
LLMGenerator（M4）实现同一 Generator 协议，外层 guardrail 不变。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..settings import GeneratorConfig
from .models import Chunk
from .query_understanding import QueryPlan
from .retrieval import RetrievalResult

_SENT_SPLIT = re.compile(r"(?<=[。！？])")


@dataclass(frozen=True)
class Citation:
    index: int
    parent_id: str
    heading_path: str
    evidence: str


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    citations: tuple[Citation, ...]
    mode: str = "offline"
    # 在线生成降级到离线时记录原因，正常离线/在线路径为空串
    fallback_reason: str = ""


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


class ExtractiveGenerator:
    def __init__(self, config: GeneratorConfig, max_evidence_sentences: int) -> None:
        self.config = config
        self.max_evidence_sentences = max_evidence_sentences

    def generate(
        self, plan: QueryPlan, retrieval: RetrievalResult
    ) -> GeneratedAnswer:
        judge_terms = set(plan.tokens)
        citations: list[Citation] = []
        chosen: list[tuple[int, str]] = []  # (引用编号, 证据句)

        for parent in retrieval.parents:
            sentences = _split_sentences(parent.text)
            scored = [
                (self._coverage(sentence, judge_terms), order, sentence)
                for order, sentence in enumerate(sentences)
            ]
            scored = [item for item in scored if item[0] > 0.0]
            scored.sort(key=lambda item: item[0], reverse=True)
            if not scored or scored[0][0] < self.config.citation_min_coverage:
                continue
            best = sorted(scored[: self.max_evidence_sentences], key=lambda x: x[1])
            evidence = " ".join(item[2] for item in best)
            # 用实际入选数编号，保证被门槛滤除的 parent 不造成角标跳号
            index = len(citations) + 1
            citations.append(
                Citation(
                    index=index,
                    parent_id=parent.chunk_id,
                    heading_path=parent.heading_path,
                    evidence=evidence,
                )
            )
            chosen.append((index, evidence))

        if not chosen:
            return GeneratedAnswer(text="", citations=(), mode="offline")

        body = " ".join(f"{evidence} [{index}]" for index, evidence in chosen)
        return GeneratedAnswer(text=body, citations=tuple(citations), mode="offline")

    @staticmethod
    def _coverage(sentence: str, judge_terms: set[str]) -> float:
        if not judge_terms:
            return 0.0
        from .tokenizer import unique_terms

        return len(judge_terms & unique_terms(sentence)) / len(judge_terms)
