"""在线模型配置：仅从环境变量 / 本地 .env 读取密钥。

设计约定：
- 真实密钥只存在于项目根的 .env（已被 .gitignore 排除），代码里不出现任何明文
- .env.example 只提交占位符，向协作者声明需要哪些变量
- 任一 Key 缺失即视为该能力关闭，上层自动回退离线内核，不报错、不阻断启动
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from ..settings import PROJECT_ROOT


@dataclass(frozen=True)
class SiliconFlowConfig:
    """硅基流动：提供 OpenAI 兼容的 bge-m3 向量接口。"""

    api_key: str
    base_url: str = "https://api.siliconflow.cn/v1"
    model: str = "BAAI/bge-m3"
    dim: int = 1024

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class ChatConfig:
    """OpenAI 兼容 chat 生成接口。

    默认与向量共用硅基流动同一个 Key（base_url 相同、仅 model 不同）；
    显式配置 DEEPSEEK_API_KEY 时可覆盖为 DeepSeek 直连，provider 记录实际来源。
    """

    api_key: str
    base_url: str = SiliconFlowConfig.base_url
    model: str = "deepseek-ai/DeepSeek-V3.1"
    provider: str = "siliconflow"  # siliconflow | deepseek

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)


@dataclass(frozen=True)
class LLMConfig:
    siliconflow: SiliconFlowConfig
    chat: ChatConfig
    request_timeout: float = 15.0

    @property
    def any_online(self) -> bool:
        return self.siliconflow.enabled or self.chat.enabled


def mask_key(key: str) -> str:
    """日志/界面用掩码：只保留前缀与末 4 位，避免明文泄露。"""
    if not key:
        return "(未配置)"
    if len(key) <= 8:
        return "****"
    return f"{key[:4]}...{key[-4:]}"


def load_llm_config() -> LLMConfig:
    """加载 .env（若存在）并读取环境变量；缺 key 时对应能力自动关闭。"""
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        # python-dotenv 为可选依赖，缺失时退化为只读系统环境变量
        pass

    sf_key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    sf_base = os.getenv("SILICONFLOW_BASE_URL", SiliconFlowConfig.base_url)
    siliconflow = SiliconFlowConfig(
        api_key=sf_key,
        base_url=sf_base,
        model=os.getenv("SILICONFLOW_EMBED_MODEL", SiliconFlowConfig.model),
    )

    # 生成侧默认复用硅基流动 Key：一个 Key 同时驱动向量与 chat，零额外配置
    # 仅当显式提供 DEEPSEEK_API_KEY 时才覆盖为 DeepSeek 直连（保留应急切换路径）
    ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if ds_key:
        chat = ChatConfig(
            api_key=ds_key,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            model=os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat"),
            provider="deepseek",
        )
    else:
        chat = ChatConfig(
            api_key=sf_key,
            base_url=sf_base,
            model=os.getenv("SILICONFLOW_CHAT_MODEL", ChatConfig.model),
            provider="siliconflow",
        )

    timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "15"))
    return LLMConfig(siliconflow=siliconflow, chat=chat, request_timeout=timeout)
