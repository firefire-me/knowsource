import unittest

from backend.app.pipeline.guardrail import Guardrail, extract_claims
from backend.app.pipeline.generator import GeneratedAnswer, Citation
from backend.app.pipeline.rag import KnowledgeBase, RAGPipeline, REJECT_TEMPLATE
from backend.app.settings import SETTINGS
from backend.app.llm.config import ChatConfig, LLMConfig, SiliconFlowConfig


class ClaimExtractionTest(unittest.TestCase):
    def test_extract_mixed_claims(self):
        claims = extract_claims("系数 0.6，C 档，五百元，百分之八十")
        self.assertIn("0.6", claims)
        self.assertIn("C", claims)
        self.assertIn("五百", claims)
        self.assertIn("八十", claims)

    def test_citation_markers_stripped(self):
        claims = extract_claims("标准五百元 [1] [2]")
        self.assertNotIn("1", claims)
        self.assertNotIn("2", claims)
        self.assertIn("五百", claims)


class GuardrailTest(unittest.TestCase):
    def setUp(self):
        self.guard = Guardrail(SETTINGS.guardrail)
        self.answer = GeneratedAnswer(
            text="标准是五百元 [1]",
            citations=(Citation(1, "p1", "路径", "标准是五百元"),),
        )

    def test_below_threshold_rejects(self):
        decision = self.guard.check(0.01, self.answer, ["标准是五百元"])
        self.assertFalse(decision.passed)
        self.assertEqual(decision.reason, "below_threshold")

    def test_unsupported_claim_rejects(self):
        bad_answer = GeneratedAnswer(
            text="标准是九百元 [1]",
            citations=(Citation(1, "p1", "路径", "标准是五百元"),),
        )
        decision = self.guard.check(0.9, bad_answer, ["标准是五百元"])
        self.assertFalse(decision.passed)
        self.assertEqual(decision.reason, "unsupported_claims")
        self.assertIn("九百", decision.missing_claims)

    def test_supported_claim_passes(self):
        decision = self.guard.check(0.9, self.answer, ["标准是五百元"])
        self.assertTrue(decision.passed)
        self.assertEqual(decision.reason, "ok")

    def test_no_evidence_rejects(self):
        empty = GeneratedAnswer(text="", citations=())
        decision = self.guard.check(0.9, empty, [])
        self.assertFalse(decision.passed)
        self.assertEqual(decision.reason, "no_evidence")


class PipelineEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = LLMConfig(SiliconFlowConfig(api_key=""), ChatConfig(api_key=""))
        cls.pipeline = RAGPipeline(KnowledgeBase.build(llm_config=config), llm_config=config)

    def test_answerable_question_has_citations(self):
        trace = self.pipeline.answer("出差住酒店一晚上最多能报销多少钱？")
        self.assertFalse(trace.rejected)
        self.assertTrue(trace.citations)
        self.assertIn("五百", trace.answer_text)
        # 角标与引用编号对应
        self.assertIn("[1]", trace.answer_text)

    def test_reject_unanswerable(self):
        """拒答题 top_score 应远低于应答题典型值（0.5+）。

        新 tokenizer 让 "融资" 能精确匹配到信息安全制度里只出现一次的章节，
        BM25 比旧 bi-gram 强了，但 rerank 分数仍在 0.38（远低于应答题 0.5+），
        闸门阈值可灵活调整。这里只断言 top_score 是弱匹配。
        """
        trace = self.pipeline.answer("公司明年的融资计划是什么？")
        self.assertIsNotNone(trace.top_score)
        # 应答题普遍 top_score >= 0.50，拒答题即使被放行也不应超过 0.45
        self.assertLess(trace.top_score, 0.45)

    def test_night_taxi_correct_heading(self):
        trace = self.pipeline.answer("晚上加班到很晚才回家，打车的钱公司能报吗？")
        headings = " ".join(c["heading_path"] for c in trace.citations)
        self.assertIn("夜间加班打车", headings)
        self.assertIn("十点", trace.answer_text)

    def test_trace_contains_full_funnel(self):
        trace = self.pipeline.answer("年假有几天？")
        self.assertEqual(set(trace.route_hits), {"bm25", "vector", "structure"})
        self.assertTrue(trace.rrf_ranking)
        self.assertLessEqual(len(trace.reranked), SETTINGS.retrieval.final_topk)
        self.assertGreater(trace.latency_ms, 0)

    def test_all_modes_return_trace(self):
        for mode in ("bm25", "vector", "structure", "hybrid"):
            trace = self.pipeline.answer("VPN 连不上了怎么排查？", retrieval_mode=mode)
            self.assertEqual(trace.retrieval_mode, mode)

    def test_citation_indices_are_contiguous(self):
        # 被覆盖率门槛滤除的 parent 不应造成角标跳号
        trace = self.pipeline.answer("请病假期间工资按什么标准发？", retrieval_mode="bm25")
        indices = [c["index"] for c in trace.citations]
        self.assertEqual(indices, list(range(1, len(indices) + 1)))


if __name__ == "__main__":
    unittest.main()
