"""标题结构索引：问题词项与 chunk 标题路径的覆盖率匹配。

BM25/向量都只看正文，结构路补足「问的是哪个制度哪一章」的信号：
标题词通常是高区分度的人工归纳（如「交通费用」「住宿标准」）。
命中同一标题的所有 child 整组召回，体现章节归属。
"""
from __future__ import annotations

from ..pipeline.models import Chunk, ScoredChunk
from ..pipeline.tokenizer import unique_terms


class StructureIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._heading_terms = [unique_terms(c.heading_path) for c in chunks]

    def search(self, query_terms: set[str], topn: int) -> list[ScoredChunk]:
        if not query_terms:
            return []
        results: list[ScoredChunk] = []
        for chunk, heading_terms in zip(self.chunks, self._heading_terms):
            overlap = query_terms & heading_terms
            if not overlap:
                continue
            # 对问题侧的覆盖率：问题词有多少能在标题里找到归属
            coverage = len(overlap) / len(query_terms)
            results.append(
                ScoredChunk(chunk_id=chunk.chunk_id, score=coverage, route="structure")
            )
        results.sort(key=lambda sc: sc.score, reverse=True)
        return results[:topn]
