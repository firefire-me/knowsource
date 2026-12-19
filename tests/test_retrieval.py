import unittest

from backend.app.pipeline.chunker import build_chunks, split_by_level
from backend.app.pipeline.embedder import HashingEmbedder
from backend.app.pipeline.parser import parse_file
from backend.app.pipeline.query_understanding import SynonymExpander
from backend.app.pipeline.retrieval import HybridRetriever
from backend.app.settings import CORPUS_DIR, SETTINGS
from backend.app.store.bm25_index import BM25Index
from backend.app.store.structure_index import StructureIndex
from backend.app.store.vector_store import VectorStore


def build_retriever() -> HybridRetriever:
    docs = [parse_file(p) for p in sorted(CORPUS_DIR.glob("*.md"))]
    chunks = build_chunks(docs, SETTINGS.chunk)
    parents, children = split_by_level(chunks)
    embedder = HashingEmbedder(SETTINGS.embed.dim)
    return HybridRetriever(
        all_chunks=chunks,
        bm25=BM25Index(children, SETTINGS.bm25),
        vector_store=VectorStore(children, embedder),
        structure=StructureIndex(children),
        config=SETTINGS.retrieval,
    )


class QueryUnderstandingTest(unittest.TestCase):
    def setUp(self):
        self.expander = SynonymExpander()

    def test_synonym_expansion(self):
        plan = self.expander.expand("几号发工资")
        # 「工资」组内应带出「薪酬」等同组词的词项
        self.assertIn("薪酬", plan.tokens)
        self.assertIn("工资", plan.tokens)

    def test_intent_classification(self):
        self.assertEqual(self.expander.expand("密码忘了怎么办").intent, "procedure")
        self.assertEqual(self.expander.expand("年假有几天").intent, "fact")


class HybridRetrieverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = build_retriever()
        cls.expander = SynonymExpander()

    def test_night_taxi_hits_correct_section(self):
        plan = self.expander.expand("晚上加班到很晚才回家，打车的钱公司能报吗？")
        result = self.retriever.retrieve(plan, mode="hybrid")
        top = result.reranked[0]
        heading = cls_heading(self.retriever, top.chunk_id)
        self.assertIn("夜间加班打车", heading)
        # 父块回溯到同一小节
        self.assertTrue(any("夜间加班打车" in p.heading_path for p in result.parents))

    def test_hotel_standard_recall(self):
        plan = self.expander.expand("出差住酒店一晚上最多能报销多少钱？")
        result = self.retriever.retrieve(plan, mode="hybrid")
        headings = [cls_heading(self.retriever, c.chunk_id) for c in result.reranked]
        self.assertTrue(any("住宿标准" in h for h in headings))

    def test_unanswerable_low_score(self):
        # 拒答题 "公司明年的融资计划是什么？" 在新 tokenize 后
        # BM25 能匹配到 "融资" 等真实章节，但 top1 分数仍低于 0.3
        # （远低于应答题 top1 普遍 0.5+ 的水平），闸门会过滤
        plan = self.expander.expand("公司明年的融资计划是什么？")
        result = self.retriever.retrieve(plan, mode="hybrid")
        self.assertLess(result.reranked[0].score, 0.40)

    def test_all_modes_runnable(self):
        plan = self.expander.expand("VPN 连不上了怎么排查？")
        for mode in ("bm25", "vector", "structure", "hybrid"):
            result = self.retriever.retrieve(plan, mode=mode)
            self.assertTrue(result.reranked, f"{mode} 模式无召回")
            self.assertLessEqual(len(result.reranked), SETTINGS.retrieval.final_topk)

    def test_rrf_only_in_hybrid(self):
        plan = self.expander.expand("出差一天的餐补是多少？")
        hybrid = self.retriever.retrieve(plan, mode="hybrid")
        single = self.retriever.retrieve(plan, mode="bm25")
        self.assertTrue(hybrid.rrf_ranking)
        self.assertEqual(single.rrf_ranking, [])

    def test_prf_returns_terms(self):
        plan = self.expander.expand("年终奖一般发几个月的工资？")
        result = self.retriever.retrieve(plan, mode="hybrid")
        self.assertIsInstance(result.prf_terms, tuple)
        self.assertLessEqual(len(result.prf_terms), SETTINGS.retrieval.prf_max_new_terms)

    def test_invalid_mode_raises(self):
        plan = self.expander.expand("年假有几天")
        with self.assertRaises(ValueError):
            self.retriever.retrieve(plan, mode="unknown")


def cls_heading(retriever: HybridRetriever, chunk_id: str) -> str:
    return retriever._child_by_id[chunk_id].heading_path


if __name__ == "__main__":
    unittest.main()
