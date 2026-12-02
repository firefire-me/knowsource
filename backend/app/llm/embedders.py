"""在线向量 Embedder：OpenAI 兼容 embeddings 接口（默认 bge-m3）。

与离线 HashingEmbedder 实现同一协议（dim / embed / embed_one），
输出统一做 L2 归一化，因此 VectorStore 的余弦检索逻辑无需任何改动。
建库或查询时若网络失败会抛出 LLMHTTPError，由 KnowledgeBase 回退离线实现。
"""
from __future__ import annotations

import numpy as np

from . import http_client
from .config import SiliconFlowConfig


class OpenAIEmbedder:
    def __init__(self, config: SiliconFlowConfig, timeout: float) -> None:
        self.config = config
        self.timeout = timeout
        self.dim = config.dim

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)

        data = http_client.post_json(
            url=f"{self.config.base_url}/embeddings",
            api_key=self.config.api_key,
            payload={"model": self.config.model, "input": texts},
            timeout=self.timeout,
        )
        try:
            # OpenAI 规范要求按 index 返回，这里显式排序防止厂商乱序
            items = sorted(data["data"], key=lambda item: item["index"])
            vectors = [
                np.asarray(item["embedding"], dtype=np.float64) for item in items
            ]
            matrix = np.stack(vectors)
        except (KeyError, TypeError, ValueError) as exc:
            raise http_client.LLMHTTPError("embeddings 返回体结构异常") from exc

        # 与 HashingEmbedder 输出约定保持一致：入库/查询向量均 L2 归一化
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return matrix / norms
