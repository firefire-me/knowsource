"""引擎选择工厂：根据 Key 配置决定在线增强还是离线内核。

单一职责：只负责"选哪个实现"，真正的调用期降级（网络异常等）
由 FallbackGenerator 与 KnowledgeBase.build 的 try/except 负责。
"""
from __future__ import annotations

from ..pipeline.embedder import HashingEmbedder
from ..pipeline.generator import ExtractiveGenerator
from ..settings import Settings
from .config import LLMConfig
from .embedders import OpenAIEmbedder
from .generators import FallbackGenerator, LLMGenerator


def build_embedder(llm_config: LLMConfig, settings: Settings):
    """返回 (embedder, 模式标签)。无硅基流动 Key 时使用离线哈希向量。"""
    sf = llm_config.siliconflow
    if not sf.enabled:
        return HashingEmbedder(settings.embed.dim), "hashing"
    return OpenAIEmbedder(sf, llm_config.request_timeout), "bge-m3"


def build_generator(llm_config: LLMConfig, settings: Settings):
    """返回 (generator, 主模式标签)。

    无 chat Key 时纯离线抽取；有 Key 时返回包装了离线兜底的
    FallbackGenerator，实际生效模式以每次答案的 GeneratedAnswer.mode 为准。
    默认 Key 来自硅基流动（与向量同一个），显式配 DeepSeek Key 时走直连。
    """
    extractive = ExtractiveGenerator(
        settings.generator, settings.guardrail.max_evidence_sentences
    )
    chat = llm_config.chat
    if not chat.enabled:
        return extractive, "offline"
    online = LLMGenerator(
        chat, llm_config.request_timeout, settings.guardrail.max_evidence_sentences
    )
    return FallbackGenerator(online, extractive), f"llm-{chat.provider}"
