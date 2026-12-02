import math
import unittest

import numpy as np

from backend.app.pipeline.embedder import HashingEmbedder
from backend.app.pipeline.models import Chunk
from backend.app.settings import BM25Config
from backend.app.store.bm25_index import BM25Index
from backend.app.store.structure_index import StructureIndex
from backend.app.store.vector_store import VectorStore
from backend.app.pipeline.tokenizer import unique_terms


def _chunk(cid: str, text: str, heading: str = "测试文档 > 章 > 节") -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id="测试文档", parent_id=cid.rsplit("::c", 1)[0],
        order=0, heading_path=heading, text=text,
        token_count=len(text), is_parent=False,
    )


CORPUS = [
    _chunk("d::p0::c0", "出差住宿标准一线城市每间夜五百元，新一线四百元", "测试文档 > 差旅 > 住宿标准"),
    _chunk("d::p1::c0", "加班到晚上十点以后可以报销回家的打车费用", "测试文档 > 交通 > 夜间加班打车"),
    _chunk("d::p2::c0", "年休假按照累计工龄分为五天十天十五天三档", "测试文档 > 休假 > 法定年假天数"),
    _chunk("d::p3::c0", "打印机刷卡取件需要先绑定工牌再输出文件", "测试文档 > 打印 > 打印机连接"),
]


class HashingEmbedderTest(unittest.TestCase):
    def setUp(self):
        self.embedder = HashingEmbedder(dim=256)

    def test_shape_and_norm(self):
        vecs = self.embedder.embed(["住宿标准", "打车报销"])
        self.assertEqual(vecs.shape, (2, 256))
        for vec in vecs:
            self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=6)

    def test_deterministic(self):
        self.assertTrue(
            np.array_equal(self.embedder.embed_one("打车费用"), self.embedder.embed_one("打车费用"))
        )

    def test_related_text_closer_than_unrelated(self):
        anchor = self.embedder.embed_one("出差住宿报销标准")
        related = self.embedder.embed_one("住宿酒店每间夜报销")
        unrelated = self.embedder.embed_one("打印机绑定工牌取件")
        self.assertGreater(
            float(anchor @ related), float(anchor @ unrelated)
        )

    def test_empty_input(self):
        self.assertEqual(self.embedder.embed([]).shape, (0, 256))


class BM25Test(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index(CORPUS, BM25Config())

    def test_ranked_hit(self):
        results = self.index.search(["打车", "报销"], topn=3)
        self.assertTrue(results)
        self.assertEqual(results[0].chunk_id, "d::p1::c0")
        self.assertEqual(results[0].route, "bm25")

    def test_no_match_returns_empty(self):
        self.assertEqual(self.index.search(["融资", "上市"], topn=3), [])

    def test_rare_term_outranks_common(self):
        # 「打印机」仅出现在一个 chunk，应把该 chunk 顶到第一
        results = self.index.search(["打印机", "工牌"], topn=2)
        self.assertEqual(results[0].chunk_id, "d::p3::c0")


class VectorStoreTest(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore(CORPUS, HashingEmbedder(dim=256))

    def test_self_is_nearest(self):
        results = self.store.search_by_text("加班到晚上十点以后可以报销回家的打车费用", topn=1)
        self.assertEqual(results[0].chunk_id, "d::p1::c0")
        self.assertAlmostEqual(results[0].score, 1.0, places=5)

    def test_topn_limit(self):
        results = self.store.search_by_text("住宿酒店报销", topn=2)
        self.assertLessEqual(len(results), 2)


class StructureIndexTest(unittest.TestCase):
    def setUp(self):
        self.index = StructureIndex(CORPUS)

    def test_heading_hit(self):
        terms = unique_terms("住宿标准是多少")
        results = self.index.search(terms, topn=3)
        self.assertTrue(results)
        self.assertEqual(results[0].chunk_id, "d::p0::c0")

    def test_no_heading_match(self):
        self.assertEqual(self.index.search({"融资", "上市"}, topn=3), [])


if __name__ == "__main__":
    unittest.main()
