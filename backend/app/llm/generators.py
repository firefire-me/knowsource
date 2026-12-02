"""在线生成器：OpenAI 兼容 chat 接口（默认硅基流动）+ 离线回退包装。

LLMGenerator 与离线 ExtractiveGenerator 实现同一 generate 协议，
但回答改由在线 chat 模型基于检索父块组织语言。安全边界不变：
- prompt 强制只能引用给定材料并标注 [n] 角标
- 外层 Guardrail 依旧对答案中的事实 claim 做原文包含性断言，LLM 编造会被拦截
- 无角标引用时返回空答案，交由 no_evidence 闸门拒答，绝不无引用放行
"""
from __future__ import annotations

import re
from dataclasses import replace

from ..pipeline.generator import (
    Citation,
    ExtractiveGenerator,
    GeneratedAnswer,
    _split_sentences,
)
from ..pipeline.query_understanding import QueryPlan
from ..pipeline.retrieval import RetrievalResult
from . import http_client
from .config import ChatConfig

_INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
_CITATION_MARK = re.compile(r"\[(\d+)\]")

_SYSTEM_PROMPT = (
    "你是企业内部知识库助手。严格遵守：\n"
    "1. 只能依据用户提供的材料回答，不得使用材料外的任何信息或常识补全；\n"
    "2. 在每个引用材料的句子末尾标注来源编号 [n]，n 对应材料编号；\n"
    "3. 若材料不足以回答问题，只回复 " + _INSUFFICIENT + "，不要解释；\n"
    "4. 用简洁中文作答，保留材料中的原始数字与专有名词。"
)


class LLMGenerator:
    def __init__(
        self, config: ChatConfig, timeout: float, max_evidence_sentences: int
    ) -> None:
        self.config = config
        # 模式标签跟随实际供应商，便于在 Trace/界面区分生成来源
        self.mode = f"llm-{config.provider}"
        self.timeout = timeout
        self.max_evidence_sentences = max_evidence_sentences
        self.last_usage: dict = {}
        self.max_output_tokens: int | None = None

    def _build_user_prompt(self, question: str, retrieval: RetrievalResult) -> str:
        lines: list[str] = ["材料："]
        for index, parent in enumerate(retrieval.parents, start=1):
            lines.append(f"[{index}] 标题：{parent.heading_path}")
            lines.append(f"正文：{parent.text}")
        lines.append("")
        lines.append(f"问题：{question}")
        return "\n".join(lines)

    def generate(
        self, plan: QueryPlan, retrieval: RetrievalResult
    ) -> GeneratedAnswer:
        parents = retrieval.parents
        self.last_usage = {}
        if not parents:
            return GeneratedAnswer(text="", citations=(), mode=self.mode)

        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": self._build_user_prompt(plan.original, retrieval)},
            ],
            "temperature": 0.0,
        }
        if self.max_output_tokens is not None:
            payload["max_tokens"] = self.max_output_tokens
        data = http_client.post_json(
            url=f"{self.config.base_url}/chat/completions",
            api_key=self.config.api_key,
            payload=payload,
            timeout=self.timeout,
        )
        if isinstance(data.get("usage"), dict):
            self.last_usage = dict(data["usage"])
        try:
            text = data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise http_client.LLMHTTPError("chat/completions 返回体结构异常") from exc

        if not text or text.startswith(_INSUFFICIENT):
            return GeneratedAnswer(text="", citations=(), mode=self.mode)

        # 只为 LLM 实际标注了角标的材料建引用，避免堆砌未被引用的来源卡片
        cited_indexes = [
            int(n)
            for n in dict.fromkeys(_CITATION_MARK.findall(text))
            if 1 <= int(n) <= len(parents)
        ]
        citations: list[Citation] = []
        for n in cited_indexes:
            parent = parents[n - 1]
            evidence = " ".join(
                _split_sentences(parent.text)[: self.max_evidence_sentences]
            )
            citations.append(
                Citation(
                    index=len(citations) + 1,
                    parent_id=parent.chunk_id,
                    heading_path=parent.heading_path,
                    evidence=evidence,
                )
            )

        if not citations:
            # LLM 未给任何可核验来源：安全拒答，交由 no_evidence 闸门处理
            return GeneratedAnswer(text="", citations=(), mode=self.mode)

        return GeneratedAnswer(
            text=text, citations=tuple(citations), mode=self.mode
        )


class FallbackGenerator:
    """优先在线生成，任何调用失败或在线自判证据不足时降级离线抽取。"""

    def __init__(self, primary: LLMGenerator, fallback: ExtractiveGenerator) -> None:
        self.primary = primary
        self.fallback = fallback

    def generate(
        self, plan: QueryPlan, retrieval: RetrievalResult
    ) -> GeneratedAnswer:
        try:
            online = self.primary.generate(plan, retrieval)
        except http_client.LLMHTTPError as exc:
            offline = self.fallback.generate(plan, retrieval)
            return replace(offline, fallback_reason=str(exc))

        if online.text:
            return online

        # 在线链路正常但未给出可用答案（证据不足/无角标），回退离线再尝试
        offline = self.fallback.generate(plan, retrieval)
        return replace(offline, fallback_reason="llm_returned_empty")
