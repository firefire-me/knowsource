"""Local knowledge retrieval tool."""
from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..pipeline.query_understanding import SynonymExpander
from ..settings import SETTINGS, Settings
from .protocol import ToolResult, ToolSpec

_VALID_MODES = ("hybrid", "bm25", "vector", "structure")


class LocalSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    mode: Literal["hybrid", "bm25", "vector", "structure"] = "hybrid"


class LocalSearchTool:
    name = "local_search"

    def __init__(self, kb: Any, settings: Settings = SETTINGS) -> None:
        self.kb = kb
        self.settings = settings
        self.expander = SynonymExpander()

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            input_schema=LocalSearchArgs.model_json_schema(),
            output_schema={
                "type": "object",
                "properties": {
                    "retrieval_trace": {"type": "object"},
                    "source_mode": {"const": "local"},
                },
                "required": ["retrieval_trace", "source_mode"],
            },
            capability="Retrieve parent evidence blocks from the local KnowSource corpus.",
            effect_type="read_only",
            timeout=10.0,
        )

    async def execute(self, args: dict[str, Any], context: dict[str, Any]) -> ToolResult:
        if self.kb is None or not hasattr(self.kb, "retriever"):
            return ToolResult.failed(
                "DEPENDENCY_UNAVAILABLE",
                "local_search requires a KnowledgeBase with a retriever.",
                retryable=False,
            )
        try:
            parsed = LocalSearchArgs.model_validate(args)
            question = parsed.question.strip()
            if not question:
                raise ValueError("question cannot be blank")
            started = time.perf_counter()
            plan, retrieval = await asyncio.to_thread(self._retrieve, question, parsed.mode)
        except Exception as exc:  # validation and retriever errors are user visible
            return ToolResult.failed(
                "LOCAL_SEARCH_FAILED",
                str(exc),
                retryable=False,
            )

        child_by_id = {
            chunk.chunk_id: chunk
            for chunk in getattr(self.kb, "all_chunks", [])
            if not getattr(chunk, "is_parent", False)
        }
        threshold = self.settings.guardrail.reject_threshold
        accepted_parent_ids = {
            child_by_id[hit.chunk_id].parent_id
            for hit in retrieval.reranked
            if hit.score >= threshold and hit.chunk_id in child_by_id
        }
        evidence = []
        parent_rows = []
        for parent in retrieval.parents:
            if parent.chunk_id not in accepted_parent_ids:
                continue
            digest = hashlib.sha256(parent.text.encode("utf-8")).hexdigest()
            ev = {
                "source_type": "local",
                "locator": parent.heading_path,
                "quote": parent.text,
                "content_hash": f"sha256:{digest}",
                "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "snapshot_id": None,
                "metadata": {
                    "chunk_id": parent.chunk_id,
                    "doc_id": parent.doc_id,
                    "heading_path": parent.heading_path,
                },
            }
            evidence.append(ev)
            parent_rows.append(
                {
                    "chunk_id": parent.chunk_id,
                    "doc_id": parent.doc_id,
                    "heading_path": parent.heading_path,
                    "text": parent.text,
                    "content_hash": ev["content_hash"],
                }
            )

        trace = {
            "question": question,
            "intent": plan.intent,
            "retrieval_mode": parsed.mode,
            "added_terms": list(plan.added_terms),
            "prf_terms": list(retrieval.prf_terms),
            "route_hits": {
                route: [
                    {"chunk_id": hit.chunk_id, "score": round(hit.score, 4)}
                    for hit in hits
                ]
                for route, hits in retrieval.route_hits.items()
            },
            "rrf_ranking": [[chunk_id, round(score, 5)] for chunk_id, score in retrieval.rrf_ranking],
            "reranked": [
                {
                    "chunk_id": hit.chunk_id,
                    "score": round(hit.score, 4),
                    "parent_id": child_by_id.get(hit.chunk_id).parent_id
                    if hit.chunk_id in child_by_id
                    else None,
                }
                for hit in retrieval.reranked
            ],
            "parents": parent_rows,
            "threshold": threshold,
            "no_results": not evidence,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
        return ToolResult.succeeded(
            {"source_mode": "local", "retrieval_trace": trace},
            evidence=evidence,
        )

    def _retrieve(self, question: str, mode: str) -> tuple[Any, Any]:
        plan = self.expander.expand(question)
        return plan, self.kb.retriever.retrieve(plan, mode=mode)
