"""Regression coverage for irrelevant local evidence and empty answers."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock

from backend.app.llm.config import ChatConfig, LLMConfig, SiliconFlowConfig
from backend.app.pipeline.models import Chunk, ScoredChunk
from backend.app.pipeline.rag import KnowledgeBase, RAGPipeline, REJECT_TEMPLATE
from backend.app.pipeline.retrieval import RetrievalResult
from backend.app.runtime import Repository, RuntimeManager, RuntimeManagerConfig
from backend.app.runtime.planners import LLMPlanner
from backend.app.settings import SETTINGS
from backend.app.tools.artifacts import FileArtifactStore
from backend.app.tools.gateway import ToolGateway
from backend.app.tools.knowledge import LocalSearchTool

OFFLINE_CONFIG = LLMConfig(
    siliconflow=SiliconFlowConfig(api_key=""), chat=ChatConfig(api_key="")
)
WEATHER_QUESTION = "对比一下今日和昨日的天气"


class LocalEvidenceTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.build(llm_config=OFFLINE_CONFIG)

    async def test_weather_has_no_evidence_but_keeps_retrieval_diagnostics(self):
        result = await LocalSearchTool(self.kb).execute({"question": WEATHER_QUESTION}, {})
        self.assertEqual(result.status, "succeeded")
        self.assertEqual(result.evidence, [])
        trace = result.output["retrieval_trace"]
        self.assertEqual(trace["parents"], [])
        self.assertTrue(trace["no_results"])
        self.assertGreater(len(trace["reranked"]), 0)
        self.assertTrue(all(hit["score"] == 0 for hit in trace["reranked"]))

    async def test_policy_question_keeps_relevant_evidence(self):
        result = await LocalSearchTool(self.kb).execute(
            {"question": "一线城市住宿标准是多少"}, {}
        )
        self.assertEqual(result.status, "succeeded")
        self.assertGreater(len(result.evidence), 0)
        self.assertTrue(any("住宿" in ev["quote"] for ev in result.evidence))
        self.assertFalse(result.output["retrieval_trace"]["no_results"])

    async def test_each_parent_requires_a_matching_child_above_configured_threshold(self):
        parents = [
            Chunk(f"p{i}", "doc", f"p{i}", i, f"制度 > {i}", f"原文{i}", 3, True)
            for i in range(3)
        ]
        children = [
            Chunk(f"c{i}", "doc", f"p{i}", i, f"制度 > {i}", f"原文{i}", 3, False)
            for i in range(3)
        ]
        threshold = 0.4
        settings = replace(SETTINGS, guardrail=replace(SETTINGS.guardrail, reject_threshold=threshold))
        hits = [ScoredChunk(f"c{i}", score, "rerank") for i, score in enumerate([0.7, threshold, threshold - 0.001])]
        # An unresolvable child must never admit an unrelated parent.
        hits.append(ScoredChunk("missing-child", 1.0, "rerank"))
        retrieval = RetrievalResult(hits, {"bm25": hits}, [], (), parents)
        kb = SimpleNamespace(all_chunks=parents + children, retriever=Mock())
        kb.retriever.retrieve.return_value = retrieval
        result = await LocalSearchTool(kb, settings).execute({"question": "制度"}, {})
        self.assertEqual([ev["metadata"]["chunk_id"] for ev in result.evidence], ["p0", "p1"])
        trace = result.output["retrieval_trace"]
        self.assertEqual([p["chunk_id"] for p in trace["parents"]], ["p0", "p1"])
        self.assertEqual(trace["threshold"], threshold)
        self.assertEqual(len(trace["reranked"]), 4)

    async def test_rag_still_rejects_weather_before_generation(self):
        pipeline = RAGPipeline(self.kb, llm_config=OFFLINE_CONFIG)
        pipeline.generator = Mock()
        trace = await asyncio.to_thread(pipeline.answer, WEATHER_QUESTION)
        self.assertTrue(trace.rejected)
        self.assertEqual(trace.answer_text, REJECT_TEMPLATE)
        self.assertEqual(trace.citations, [])
        pipeline.generator.generate.assert_not_called()


class EmptyRuntimeTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.build(llm_config=OFFLINE_CONFIG)

    async def test_empty_model_synthesis_never_calls_provider(self):
        planner = LLMPlanner(OFFLINE_CONFIG)
        planner._call_llm = AsyncMock(side_effect=AssertionError("unexpected model call"))
        answer = await planner.synthesize({"goal": WEATHER_QUESTION}, [])
        self.assertEqual(answer, REJECT_TEMPLATE)
        planner._call_llm.assert_not_awaited()

    async def test_empty_runtime_skips_model_budget_and_synthesis(self):
        with tempfile.TemporaryDirectory() as root:
            repo = Repository(root)
            run = repo.create_run({
                "request_key": "empty-llm", "goal": WEATHER_QUESTION,
                "preset": "plan_execute", "planner_mode": "llm", "source_mode": "replay",
            })
            manager = RuntimeManager(repo, config=RuntimeManagerConfig(auto_schedule=False))
            manager.llm_planner.synthesize = AsyncMock(side_effect=AssertionError("unexpected synthesis"))
            result = await manager._build_result(run["run_id"])
            self.assertEqual(result["answer_text"], REJECT_TEMPLATE)
            self.assertEqual(result["citations"], [])
            self.assertEqual(repo.get_run(run["run_id"])["budget"]["used"]["model_steps"], 0)
            manager.llm_planner.synthesize.assert_not_awaited()

    async def test_real_agent_runs_return_empty_weather_and_valid_policy(self):
        with tempfile.TemporaryDirectory() as root:
            repo = Repository(root)
            artifacts = FileArtifactStore(root + "/artifacts")
            gateway = ToolGateway(self.kb, artifacts)
            manager = RuntimeManager(repo, gateway=gateway, artifact_store=artifacts,
                                     config=RuntimeManagerConfig(llm_config=OFFLINE_CONFIG))
            await manager.start()
            try:
                for preset in ("plan_execute", "react", "multi_agent"):
                    with self.subTest(preset=preset):
                        run = await manager.submit({
                            "request_key": f"weather-{preset}", "goal": WEATHER_QUESTION,
                            "preset": preset, "planner_mode": "demo", "source_mode": "replay",
                        })
                        await self._wait_completed(manager, run["run_id"])
                        detail = manager.get_detail(run["run_id"])
                        self.assertEqual(detail["result"]["answer_text"], REJECT_TEMPLATE)
                        self.assertEqual(detail["result"]["citations"], [])
                        self.assertEqual(detail["evidence"], [])
                        self.assertEqual(detail["budget"]["used"]["model_steps"], 0)
                run = await manager.submit({
                    "request_key": "policy", "goal": "一线城市住宿标准是多少",
                    "preset": "plan_execute", "planner_mode": "demo", "source_mode": "replay",
                })
                await self._wait_completed(manager, run["run_id"])
                detail = manager.get_detail(run["run_id"])
                self.assertGreater(len(detail["result"]["citations"]), 0)
                self.assertNotEqual(detail["result"]["answer_text"], REJECT_TEMPLATE)
            finally:
                await manager.close()

    async def _wait_completed(self, manager, run_id):
        deadline = asyncio.get_running_loop().time() + 6
        while asyncio.get_running_loop().time() < deadline:
            run = manager.repository.get_run(run_id)
            if run["status"] in {"completed", "failed"}:
                self.assertEqual(run["status"], "completed", run.get("error"))
                return
            await asyncio.sleep(0.03)
        self.fail("runtime did not finish")
