"""混合检索编排：三路召回 → RRF 融合 → 确定性 rerank → 父块回溯。

所有打分都是 0~1 区间的可解释特征组合，拒答阈值直接作用于 rerank 分。
检索模式支持 bm25 / vector / structure / hybrid 四态对照。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..settings import RetrievalConfig
from ..store.bm25_index import BM25Index
from ..store.structure_index import StructureIndex
from ..store.vector_store import VectorStore
from .models import Chunk, ScoredChunk
from .query_understanding import QueryPlan
from .tokenizer import tokenize, unique_terms

_VALID_MODES = ("hybrid", "bm25", "vector", "structure")


@dataclass
class RetrievalResult:
    reranked: list[ScoredChunk]                      # final_topk child，rerank 分降序
    route_hits: dict[str, list[ScoredChunk]]         # 各路原始召回，供漏斗可视化
    rrf_ranking: list[tuple[str, float]]             # RRF 融合排名（hybrid 模式）
    prf_terms: tuple[str, ...]                       # PRF 实际注入的新词
    parents: list[Chunk]                             # 回溯去重后的父块（生成上下文）


class HybridRetriever:
    def __init__(
        self,
        all_chunks: list[Chunk],
        bm25: BM25Index,
        vector_store: VectorStore,
        structure: StructureIndex,
        config: RetrievalConfig,
    ) -> None:
        self.bm25 = bm25
        self.vector_store = vector_store
        self.structure = structure
        self.config = config
        self._parent_by_id = {c.chunk_id: c for c in all_chunks if c.is_parent}
        self._child_by_id = {c.chunk_id: c for c in all_chunks if not c.is_parent}
        self._child_terms = {
            c.chunk_id: unique_terms(c.text) for c in all_chunks if not c.is_parent
        }
        self._heading_terms = {
            c.chunk_id: unique_terms(c.heading_path)
            for c in all_chunks
            if not c.is_parent
        }
        # 语料内最大 IDF；未登录词（问题里有、语料里无）赋此高权重，
        # 使其匹配失败时重罚，避免「公司/中午」等泛词撑起覆盖率
        idf_values = [bm25.idf_of(t) for t in bm25._idf]
        self._max_idf = max(idf_values) if idf_values else 1.0

    def _term_weight(self, term: str) -> float:
        idf = self.bm25.idf_of(term)
        return idf if idf > 0.0 else self._max_idf

    # ---------- PRF：Rocchio 思想的确定性落地 ----------
    def _pseudorelevance_feedback(self, base_tokens: tuple[str, ...]) -> list[str]:
        initial = self.bm25.search(list(base_tokens), self.config.prf_topn)
        base_set = set(base_tokens)
        term_idf: dict[str, float] = {}
        for hit in initial:
            for tok in set(self.bm25.tokens_of(hit.chunk_id)):
                if tok in base_set:
                    continue
                term_idf[tok] = max(term_idf.get(tok, 0.0), self.bm25.idf_of(tok))
        return sorted(term_idf, key=lambda t: term_idf[t], reverse=True)[
            : self.config.prf_max_new_terms
        ]

    # ---------- RRF：只依赖排名，绕开两路分数量纲不一致 ----------
    @staticmethod
    def _rrf(rank_lists: list[list[ScoredChunk]], k: int) -> list[tuple[str, float]]:
        fused: dict[str, float] = {}
        for ranked in rank_lists:
            for rank, hit in enumerate(ranked):
                fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(fused.items(), key=lambda pair: pair[1], reverse=True)

    # ---------- 确定性 rerank：IDF 加权覆盖率 + 词序邻近 + 标题归属 ----------
    def _rerank_score(
        self, chunk_id: str, query_plan: QueryPlan, final_terms: set[str]
    ) -> float:
        chunk_terms = self._child_terms[chunk_id]
        total_weight = sum(self._term_weight(t) for t in final_terms) or 1.0
        matched_weight = sum(
            self._term_weight(t) for t in final_terms if t in chunk_terms
        )
        coverage = matched_weight / total_weight

        original_bigrams = [
            t for t in tokenize(query_plan.original) if len(t) == 2
        ]
        chunk_text = self._child_by_id[chunk_id].text
        if original_bigrams:
            ordered = sum(1 for bg in original_bigrams if bg in chunk_text)
            proximity = ordered / len(original_bigrams)
        else:
            proximity = 0.0

        heading_weight = sum(
            self._term_weight(t)
            for t in final_terms
            if t in self._heading_terms[chunk_id]
        )
        heading_bonus = heading_weight / total_weight

        return 0.60 * coverage + 0.20 * proximity + 0.20 * heading_bonus

    def retrieve(self, plan: QueryPlan, mode: str = "hybrid") -> RetrievalResult:
        if mode not in _VALID_MODES:
            raise ValueError(f"未知检索模式 {mode}，可选 {_VALID_MODES}")

        prf_terms = self._pseudorelevance_feedback(plan.tokens)
        # PRF 词只服务于召回（扩大候选集）；相关性判定只用原始查询词，
        # 否则无答案问题的噪声初检会被 PRF 词「自我实现」式抬高分数
        final_tokens = tuple(dict.fromkeys([*plan.tokens, *prf_terms]))
        recall_terms = set(final_tokens)
        judge_terms = set(plan.tokens)
        topn = self.config.per_route_topn

        bm25_hits = self.bm25.search(list(final_tokens), topn)
        vector_hits = self.vector_store.search_by_text(plan.expanded_text, topn)
        structure_hits = self.structure.search(recall_terms, topn)
        route_hits = {
            "bm25": bm25_hits,
            "vector": vector_hits,
            "structure": structure_hits,
        }

        if mode == "hybrid":
            rrf_ranking = self._rrf(
                [bm25_hits, vector_hits, structure_hits], self.config.rrf_k
            )
            candidate_ids = [cid for cid, _ in rrf_ranking]
        else:
            rrf_ranking = []
            candidate_ids = [hit.chunk_id for hit in route_hits[mode]]

        scored = [
            ScoredChunk(
                chunk_id=cid,
                score=self._rerank_score(cid, plan, judge_terms),
                route="rerank",
            )
            for cid in candidate_ids
        ]
        scored.sort(key=lambda sc: sc.score, reverse=True)
        reranked = scored[: self.config.final_topk]

        parent_ids = list(dict.fromkeys(self._child_by_id[c.chunk_id].parent_id for c in reranked))
        parents = [self._parent_by_id[pid] for pid in parent_ids if pid in self._parent_by_id]

        return RetrievalResult(
            reranked=reranked,
            route_hits=route_hits,
            rrf_ranking=rrf_ranking,
            prf_terms=tuple(prf_terms),
            parents=parents,
        )
