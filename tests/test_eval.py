"""M2 评测体系单测：纯函数指标 + 归因决策树 + 端到端报告，全部离线确定性。"""
import unittest

from backend.app.eval import metrics
from backend.app.eval.attribution import (
    GENERATION_GAP,
    GUARDRAIL_ERROR,
    OK,
    RANK_FAILURE,
    RETRIEVAL_MISS,
    CaseSignals,
    attribute,
)
from backend.app.eval.ground_truth import (
    child_to_parent_id,
    ranked_parent_ids,
    recalled_parent_set,
    resolve_expected_parents,
)
from backend.app.eval.runner import EvalRunner, compare_reports
from backend.app.eval.threshold import best_threshold, scan_thresholds
from backend.app.pipeline.rag import KnowledgeBase, RAGPipeline
from backend.app.llm.config import ChatConfig, LLMConfig, SiliconFlowConfig


def offline_pipeline():
    config = LLMConfig(SiliconFlowConfig(api_key=""), ChatConfig(api_key=""))
    return RAGPipeline(KnowledgeBase.build(llm_config=config), llm_config=config)


class GroundTruthTest(unittest.TestCase):
    def test_child_to_parent(self):
        self.assertEqual(child_to_parent_id("手册::p3::c2"), "手册::p3")
        # parent 自身 id 不含 ::c，原样返回
        self.assertEqual(child_to_parent_id("手册::p3"), "手册::p3")

    def test_ranked_parent_dedup_keep_order(self):
        ids = ["d::p1::c0", "d::p1::c1", "d::p2::c0", "d::p1::c2"]
        self.assertEqual(ranked_parent_ids(ids), ["d::p1", "d::p2"])

    def test_recalled_parent_set(self):
        route_hits = {
            "bm25": [{"chunk_id": "d::p1::c0", "score": 1.0}],
            "vector": [{"chunk_id": "d::p1::c1", "score": 1.0},
                       {"chunk_id": "d::p2::c0", "score": 1.0}],
        }
        self.assertEqual(recalled_parent_set(route_hits), {"d::p1", "d::p2"})

    def test_resolve_expected_parents(self):
        pipe = offline_pipeline()
        loc = [{"doc": "IT服务FAQ", "heading_contains": "VPN 常见故障"}]
        expected = resolve_expected_parents(loc, pipe.kb.parents)
        self.assertEqual(expected, {"IT服务FAQ::p5"})


class MetricsTest(unittest.TestCase):
    def test_hit_at_k(self):
        ranked = ["a", "b", "c"]
        self.assertEqual(metrics.hit_at_k(ranked, {"b"}, 1), 0.0)
        self.assertEqual(metrics.hit_at_k(ranked, {"b"}, 2), 1.0)
        self.assertEqual(metrics.hit_at_k(ranked, set(), 2), 0.0)

    def test_reciprocal_rank(self):
        self.assertEqual(metrics.reciprocal_rank(["a", "b"], {"b"}), 0.5)
        self.assertEqual(metrics.reciprocal_rank(["a"], {"x"}), 0.0)

    def test_ndcg_perfect_and_partial(self):
        # 相关项排第一即理想排序，nDCG=1
        self.assertEqual(metrics.ndcg_at_k(["a", "x"], {"a"}, 2), 1.0)
        # 唯一相关项排第二，DCG < IDCG
        self.assertLess(metrics.ndcg_at_k(["x", "a"], {"a"}, 2), 1.0)
        self.assertGreater(metrics.ndcg_at_k(["x", "a"], {"a"}, 2), 0.0)

    def test_keypoint_coverage(self):
        self.assertEqual(metrics.keypoint_coverage("含十天年假", ["十天", "五天"]), 0.5)
        self.assertEqual(metrics.keypoint_coverage("十天", ["十天"]), 1.0)
        self.assertIsNone(metrics.keypoint_coverage("任意", []))

    def test_confusion_matrix(self):
        # (should, predicted)：TP, TN, FP(幻觉), FN(保守)
        pairs = [(True, True), (False, False), (False, True), (True, False)]
        cm = metrics.confusion_matrix(pairs)
        self.assertEqual((cm.tp, cm.tn, cm.fp, cm.fn), (1, 1, 1, 1))
        self.assertEqual(cm.accuracy, 0.5)
        self.assertEqual(cm.precision, 0.5)
        self.assertEqual(cm.recall, 0.5)
        self.assertEqual(cm.f1, 0.5)

    def test_confusion_zero_division_safe(self):
        cm = metrics.confusion_matrix([(False, False), (False, False)])
        self.assertEqual(cm.f1, 0.0)
        self.assertEqual(cm.recall, 0.0)


class ThresholdTest(unittest.TestCase):
    def test_scan_and_best(self):
        # 两题：应答题 score=0.2，拒答题 score=0.1
        pairs = [(0.2, True), (0.1, False)]
        points = scan_thresholds(pairs, [0.05, 0.13, 0.15, 0.3])
        by_t = {p.threshold: p for p in points}
        # 阈值 0.13：两题都判对（0.2>=0.13 答，0.1<0.13 拒）
        self.assertEqual(by_t[0.13].accuracy, 1.0)
        # 阈值 0.05：拒答题 0.1 也放行 → 1 个 FP
        self.assertEqual(by_t[0.05].fp, 1)
        # 阈值 0.3：应答题也被拒 → 1 个 FN
        self.assertEqual(by_t[0.3].fn, 1)
        best = best_threshold(points)
        self.assertEqual(best.threshold, 0.13)


class AttributionTest(unittest.TestCase):
    def _signals(self, **kw):
        base = dict(
            should_answer=True,
            rejected=False,
            relevant_parents=frozenset({"p1"}),
            recalled_parents=frozenset({"p1", "p2"}),
            keypoint_coverage=1.0,
            generation_gap_below=1.0,
        )
        base.update(kw)
        return CaseSignals(**base)

    def test_ok_answerable(self):
        self.assertEqual(attribute(self._signals()), OK)

    def test_retrieval_miss(self):
        sig = self._signals(
            rejected=True, recalled_parents=frozenset({"p9"})
        )
        self.assertEqual(attribute(sig), RETRIEVAL_MISS)

    def test_rank_failure(self):
        # 召回到了 p1 但被阈值拦下
        sig = self._signals(rejected=True)
        self.assertEqual(attribute(sig), RANK_FAILURE)

    def test_generation_gap(self):
        sig = self._signals(keypoint_coverage=0.5)
        self.assertEqual(attribute(sig), GENERATION_GAP)

    def test_guardrail_error_and_reject_ok(self):
        reject_sig = self._signals(
            should_answer=False, rejected=False,
            relevant_parents=frozenset(), recalled_parents=frozenset({"p9"}),
            keypoint_coverage=None,
        )
        self.assertEqual(attribute(reject_sig), GUARDRAIL_ERROR)
        reject_ok = self._signals(
            should_answer=False, rejected=True,
            relevant_parents=frozenset(), recalled_parents=frozenset(),
            keypoint_coverage=None,
        )
        self.assertEqual(attribute(reject_ok), OK)


class RunnerEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = offline_pipeline()
        cls.runner = EvalRunner(cls.pipe)
        cls.report = cls.runner.run("hybrid")

    def test_report_shape(self):
        self.assertEqual(self.report.case_count, 18)
        self.assertEqual(self.report.answerable_count, 15)

    def test_gate_perfect(self):
        self.assertEqual(self.report.gate_accuracy, 1.0)
        self.assertEqual(self.report.confusion["fp"], 0)
        self.assertEqual(self.report.confusion["fn"], 0)
        self.assertEqual(self.report.confusion["f1"], 1.0)

    def test_retrieval_metrics_snapshot(self):
        # 当前真实快照：所有期望小节在 top3 内，top1 命中 11/15
        self.assertEqual(self.report.hit_at_k[3], 1.0)
        self.assertEqual(self.report.hit_at_k[5], 1.0)
        self.assertAlmostEqual(self.report.hit_at_k[1], 0.7333, places=4)
        self.assertAlmostEqual(self.report.mrr, 0.8556, places=4)

    def test_vpn_generation_gap_attributed(self):
        vpn = next(c for c in self.report.cases if c.id == "vpn_troubleshoot")
        self.assertEqual(vpn.attribution, GENERATION_GAP)
        self.assertEqual(vpn.keypoint_coverage, 0.0)
        # 归因计数与之吻合
        self.assertEqual(self.report.attribution_counts[GENERATION_GAP], 1)

    def test_threshold_scan_picks_current(self):
        # 数据支撑的最优阈值恰好是当前设定 0.13
        self.assertEqual(self.report.best_threshold.threshold, 0.13)
        self.assertEqual(len(self.report.threshold_curve), 26)

    def test_ab_diff(self):
        bm25 = self.runner.run("bm25")
        diff = compare_reports(self.report, bm25)
        self.assertEqual(diff.mode_a, "hybrid")
        self.assertEqual(diff.mode_b, "bm25")
        self.assertIn("mrr", diff.metric_deltas)
        self.assertIn("hit@1", diff.metric_deltas)


if __name__ == "__main__":
    unittest.main()
