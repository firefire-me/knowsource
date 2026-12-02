"""手写 Okapi BM25 关键词索引，原理可见、参数可配。"""
from __future__ import annotations

import math
from collections import Counter

from ..pipeline.models import Chunk, ScoredChunk
from ..pipeline.tokenizer import tokenize
from ..settings import BM25Config


class BM25Index:
    def __init__(self, chunks: list[Chunk], config: BM25Config) -> None:
        self.chunks = chunks
        self.config = config
        self._doc_tokens = [tokenize(c.text) for c in chunks]
        self._doc_tfs = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lens = [len(toks) for toks in self._doc_tokens]
        self._avgdl = (sum(self._doc_lens) / len(self._doc_lens)) or 1.0

        n_docs = len(chunks)
        df: Counter[str] = Counter()
        for tfs in self._doc_tfs:
            df.update(tfs.keys())
        # IDF 采用下限保护的 Okapi 形式，结果恒正，常见词权重自然趋零
        self._idf = {
            term: math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            for term, doc_freq in df.items()
        }

    def idf_of(self, term: str) -> float:
        """供 PRF 挑选高区分度扩展词。"""
        return self._idf.get(term, 0.0)

    def tokens_of(self, chunk_id: str) -> list[str]:
        for chunk, toks in zip(self.chunks, self._doc_tokens):
            if chunk.chunk_id == chunk_id:
                return toks
        return []

    def search(self, query_tokens: list[str], topn: int) -> list[ScoredChunk]:
        scores = [0.0] * len(self.chunks)
        q_terms = set(query_tokens)
        for term in q_terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for idx, tfs in enumerate(self._doc_tfs):
                tf = tfs.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.config.k1 * (
                    1.0 - self.config.b
                    + self.config.b * self._doc_lens[idx] / self._avgdl
                )
                scores[idx] += idf * (tf * (self.config.k1 + 1.0)) / denom

        ranked = sorted(
            ((i, s) for i, s in enumerate(scores) if s > 0.0),
            key=lambda pair: pair[1],
            reverse=True,
        )[:topn]
        return [
            ScoredChunk(chunk_id=self.chunks[i].chunk_id, score=s, route="bm25")
            for i, s in ranked
        ]
