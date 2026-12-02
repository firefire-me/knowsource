"""RAG 显式流水线：查询理解 → 混合检索 → 生成 → 防护，全程产出 Trace。

KnowledgeBase 负责一次性构建索引；RAGPipeline 每次问答复用同一索引，
把每一步中间产物写入 RAGTrace，作为前端可视化与离线评测的共同数据源。
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..llm.config import LLMConfig, load_llm_config
from ..llm.factory import build_embedder, build_generator
from ..llm.http_client import LLMHTTPError
from ..settings import CORPUS_DIR, SETTINGS, Settings
from ..store.bm25_index import BM25Index
from ..store.structure_index import StructureIndex
from ..store.vector_store import VectorStore
from .chunker import build_chunks, split_by_level
from .embedder import HashingEmbedder
from .generator import GeneratedAnswer
from .guardrail import Guardrail, GuardrailDecision
from .models import Chunk
from .parser import parse_file
from .query_understanding import SynonymExpander
from .retrieval import HybridRetriever, RetrievalResult

REJECT_TEMPLATE = "没有找到相关信息。"


@dataclass
class RAGTrace:
    question: str
    intent: str
    retrieval_mode: str
    added_terms: list[str]
    prf_terms: list[str]
    route_hits: dict[str, list[dict]]
    rrf_ranking: list[list]
    reranked: list[dict]
    top_score: float
    threshold: float
    rejected: bool
    reject_reason: str
    answer_text: str
    citations: list[dict]
    guardrail_reason: str
    missing_claims: list[str]
    latency_ms: float
    # M4 在线增强可观测字段（带默认值，不影响离线构造）
    embedder_mode: str = "hashing"      # hashing | bge-m3 | hashing-fallback
    generator_mode: str = "offline"     # offline | llm-siliconflow | llm-deepseek
    fallback_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class KnowledgeBase:
    def __init__(
        self,
        documents,
        all_chunks: list[Chunk],
        retriever: HybridRetriever,
        embedder_mode: str = "hashing",
    ):
        self.documents = documents
        self.all_chunks = all_chunks
        self.parents, self.children = split_by_level(all_chunks)
        self.retriever = retriever
        self.embedder_mode = embedder_mode

    @classmethod
    def build(
        cls,
        corpus_dir: Path = CORPUS_DIR,
        settings: Settings = SETTINGS,
        llm_config: LLMConfig | None = None,
    ) -> "KnowledgeBase":
        if llm_config is None:
            llm_config = load_llm_config()
        documents = [parse_file(p) for p in sorted(corpus_dir.glob("*.md"))]
        all_chunks = build_chunks(documents, settings.chunk)
        parents, children = split_by_level(all_chunks)

        embedder, embedder_mode = build_embedder(llm_config, settings)
        try:
            vector_store = VectorStore(children, embedder)
        except LLMHTTPError:
            # 在线向量建库失败（断网/Key 失效/超时）：整套回退离线哈希重建，保证可用
            embedder = HashingEmbedder(settings.embed.dim)
            embedder_mode = "hashing-fallback"
            vector_store = VectorStore(children, embedder)

        retriever = HybridRetriever(
            all_chunks=all_chunks,
            bm25=BM25Index(children, settings.bm25),
            vector_store=vector_store,
            structure=StructureIndex(children),
            config=settings.retrieval,
        )
        return cls(documents, all_chunks, retriever, embedder_mode=embedder_mode)


class RAGPipeline:
    def __init__(
        self,
        kb: KnowledgeBase,
        settings: Settings = SETTINGS,
        llm_config: LLMConfig | None = None,
    ) -> None:
        if llm_config is None:
            llm_config = load_llm_config()
        self.kb = kb
        self.settings = settings
        self.llm_config = llm_config
        self.expander = SynonymExpander()
        self.generator, self.generator_mode = build_generator(llm_config, settings)
        self.guardrail = Guardrail(settings.guardrail)

    def answer(self, question: str, retrieval_mode: str = "hybrid") -> RAGTrace:
        start = time.perf_counter()
        plan = self.expander.expand(question)
        retrieval = self.kb.retriever.retrieve(plan, mode=retrieval_mode)
        top_score = retrieval.reranked[0].score if retrieval.reranked else 0.0

        # 第一道闸门：阈值预检不过直接拒答，不浪费生成
        if top_score < self.settings.guardrail.reject_threshold:
            answer = GeneratedAnswer(text="", citations=())
            decision = self.guardrail.check(top_score, answer, cited_texts=[])
            gen_mode = self.generator_mode
            fb_reason = ""
        else:
            # 阈值通过后才生成，再走第二道忠实度断言闸门
            answer = self.generator.generate(plan, retrieval)
            cited_texts = [p.text for p in retrieval.parents]
            decision = self.guardrail.check(top_score, answer, cited_texts)
            gen_mode = answer.mode
            fb_reason = answer.fallback_reason

        rejected = not decision.passed
        answer_text = REJECT_TEMPLATE if rejected else answer.text

        return RAGTrace(
            question=question,
            intent=plan.intent,
            retrieval_mode=retrieval_mode,
            added_terms=list(plan.added_terms),
            prf_terms=list(retrieval.prf_terms),
            route_hits={
                route: [{"chunk_id": h.chunk_id, "score": round(h.score, 4)} for h in hits]
                for route, hits in retrieval.route_hits.items()
            },
            rrf_ranking=[[cid, round(s, 5)] for cid, s in retrieval.rrf_ranking],
            reranked=[
                {"chunk_id": sc.chunk_id, "score": round(sc.score, 4)} for sc in retrieval.reranked
            ],
            top_score=round(top_score, 4),
            threshold=decision.threshold,
            rejected=rejected,
            reject_reason=decision.reason if rejected else "",
            answer_text=answer_text,
            citations=[
                {
                    "index": c.index,
                    "parent_id": c.parent_id,
                    "heading_path": c.heading_path,
                    "evidence": c.evidence,
                }
                for c in answer.citations
            ],
            guardrail_reason=decision.reason,
            missing_claims=list(decision.missing_claims),
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            embedder_mode=self.kb.embedder_mode,
            generator_mode=gen_mode,
            fallback_reason=fb_reason,
        )
