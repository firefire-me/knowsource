"""极简向量库：numpy 余弦检索 + 内存矩阵。

演示规模（百级 chunk）暴力扫描即可，无需 ANN；VectorStore 的接口协议
保留了未来替换为 Chroma/faiss 的扩展点。所有向量入库前已 L2 归一化，
余弦相似度退化为矩阵点积。
"""
from __future__ import annotations

import numpy as np

from ..pipeline.embedder import Embedder
from ..pipeline.models import Chunk, ScoredChunk


class VectorStore:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self._matrix = embedder.embed([c.text for c in chunks])
        self._id_by_idx = [c.chunk_id for c in chunks]

    def search_by_text(self, query_text: str, topn: int) -> list[ScoredChunk]:
        query_vec = self.embedder.embed_one(query_text)
        return self.search_by_vector(query_vec, topn)

    def search_by_vector(self, query_vec: np.ndarray, topn: int) -> list[ScoredChunk]:
        if self._matrix.shape[0] == 0:
            return []
        cosine = self._matrix @ query_vec
        topn = min(topn, len(self.chunks))
        # argpartition 取候选后再精确排序，避免全量排序
        cand = np.argpartition(-cosine, topn - 1)[:topn]
        ranked = sorted(cand, key=lambda idx: float(cosine[idx]), reverse=True)
        return [
            ScoredChunk(
                chunk_id=self._id_by_idx[int(idx)],
                score=float(cosine[int(idx)]),
                route="vector",
            )
            for idx in ranked
            if cosine[int(idx)] > 0.0
        ]
