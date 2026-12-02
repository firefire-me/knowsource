"""查询理解：意图分类 + 同义词典扩展（无模型确定性实现）。

PRF 伪相关反馈依赖 BM25 索引，放在 retrieval 层编排，本模块只做
不依赖索引的查询改写，保证职责单一、可独立单测。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..settings import SYNONYMS_PATH
from .tokenizer import tokenize

_PROCEDURE_HINTS = ("怎么办", "如何", "怎么", "流程", "步骤", "怎样", "咋")


@dataclass(frozen=True)
class QueryPlan:
    original: str
    expanded_text: str        # 原文拼接同义词扩展词，供向量路使用
    tokens: tuple[str, ...]   # 扩展后去重词项，供 BM25/结构路使用
    intent: str               # fact（事实/数值） | procedure（流程）
    added_terms: tuple[str, ...]


class SynonymExpander:
    def __init__(self, synonyms_path: Path = SYNONYMS_PATH) -> None:
        data = json.loads(synonyms_path.read_text(encoding="utf-8"))
        self._term_to_group: dict[str, frozenset[str]] = {}
        for group in data["groups"]:
            terms = frozenset(group["terms"])
            for term in terms:
                self._term_to_group[term] = terms

    def expand(self, question: str) -> QueryPlan:
        original_tokens = tokenize(question)
        original_set = set(original_tokens)

        added: set[str] = set()
        for token in original_tokens:
            group = self._term_to_group.get(token)
            if group:
                added.update(group)
        # 扩展词也要经过 tokenizer，保持词项空间一致
        added_tokens = tuple(
            sorted({t for w in added for t in tokenize(w) if t not in original_set})
        )
        tokens = tuple(dict.fromkeys([*original_tokens, *added_tokens]))
        expanded_text = question + " " + " ".join(added_tokens)
        intent = "procedure" if any(h in question for h in _PROCEDURE_HINTS) else "fact"
        return QueryPlan(
            original=question,
            expanded_text=expanded_text,
            tokens=tokens,
            intent=intent,
            added_terms=added_tokens,
        )
