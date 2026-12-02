import unittest

from backend.app.pipeline.chunker import build_chunks, split_by_level
from backend.app.pipeline.parser import parse_markdown
from backend.app.settings import ChunkConfig

SAMPLE = """# 测试制度

> acl_tags: ["confidential", "hr"]
> 这行是说明引用，不应进入正文。

## 第一章 总则

### 1.1 第一条

这是第一节正文，包含关键词住宿与报销。

### 1.2 第二条

这是第二节正文。
"""

LONG_SECTION = "# 长文\n\n## 章\n\n### 1.1 长节\n\n" + "甲" * 1000


class ParserTest(unittest.TestCase):
    def setUp(self):
        self.doc = parse_markdown(SAMPLE, doc_id="测试制度", title="测试制度")

    def test_acl_tags(self):
        self.assertEqual(self.doc.acl_tags, ("confidential", "hr"))

    def test_heading_path(self):
        paths = [" > ".join(s.heading_path) for s in self.doc.sections]
        self.assertIn("测试制度 > 第一章 总则 > 1.1 第一条", paths)

    def test_quote_excluded_from_body(self):
        for section in self.doc.sections:
            self.assertNotIn("不应进入正文", section.text)

    def test_body_content(self):
        first = next(s for s in self.doc.sections if s.heading_path[-1] == "1.1 第一条")
        self.assertIn("住宿", first.text)


class ChunkerTest(unittest.TestCase):
    def setUp(self):
        doc = parse_markdown(SAMPLE, doc_id="测试制度", title="测试制度")
        self.chunks = build_chunks([doc], ChunkConfig())
        self.parents, self.children = split_by_level(self.chunks)

    def test_parent_child_structure(self):
        self.assertGreaterEqual(len(self.parents), 2)
        self.assertGreaterEqual(len(self.children), 2)
        for child in self.children:
            self.assertFalse(child.is_parent)
            self.assertEqual(child.parent_id, child.chunk_id.rsplit("::c", 1)[0])

    def test_heading_path_inherited(self):
        child = self.children[0]
        self.assertTrue(child.heading_path.startswith("测试制度 >"))
        self.assertIn("1.1", child.heading_path)

    def test_deterministic_ids(self):
        doc = parse_markdown(SAMPLE, doc_id="测试制度", title="测试制度")
        again = build_chunks([doc], ChunkConfig())
        self.assertEqual(
            [c.chunk_id for c in self.chunks], [c.chunk_id for c in again]
        )

    def test_long_section_sliding_window(self):
        doc = parse_markdown(LONG_SECTION, doc_id="长文", title="长文")
        chunks = build_chunks([doc], ChunkConfig(child_size=200, child_overlap=50))
        parents, children = split_by_level(chunks)
        # 1000 字小节必然切出多个 child
        self.assertGreater(len(children), 1)
        # overlap 使相邻 child 存在内容重叠
        self.assertIn(children[1].text[:10], children[0].text + children[1].text)
        # 所有 child 都回溯到同一个 parent
        self.assertEqual(len({c.parent_id for c in children}), len(parents))


if __name__ == "__main__":
    unittest.main()
