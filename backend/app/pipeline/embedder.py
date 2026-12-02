"""向量化组件：Embedder 协议 + 离线哈希实现。

HashingEmbedder 用 hashing trick 把词项映射到固定维向量：
- md5 取模保证跨进程确定性（不能用 Python 内置 hash，其带随机化种子）
- 1+log(tf) 词频加权，抑制高频词项
- L2 归一化后余弦相似度即向量点积
在线 OpenAIEmbedder（M4）实现同一协议，调用方无需改动。
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol

import numpy as np

from .tokenizer import tokenize


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _bucket(self, token: str) -> int:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(digest, 16) % self.dim

    def embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        counts = Counter(tokenize(text))
        for token, tf in counts.items():
            vec[self._bucket(token)] += 1.0 + math.log(tf)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)
        return np.stack([self.embed_one(text) for text in texts])
