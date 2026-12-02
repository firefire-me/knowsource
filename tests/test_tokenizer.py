import unittest

from backend.app.pipeline.tokenizer import tokenize, unique_terms


class TokenizerTest(unittest.TestCase):
    def test_english_lowercased_and_number_kept(self):
        self.assertIn("vpn", tokenize("VPN 连不上"))
        self.assertIn("500", tokenize("报销 500 元"))
        self.assertIn("1.5", tokenize("系数 1.5"))

    def test_chinese_bigram(self):
        tokens = tokenize("住宿标准")
        # 剔除功能字后相邻字组成 bigram
        self.assertIn("住宿", tokens)
        self.assertIn("宿标", tokens)
        self.assertIn("标准", tokens)

    def test_single_char_fallback(self):
        self.assertEqual(tokenize("假"), ["假"])

    def test_deterministic(self):
        text = "晚上加班到十点以后回家打车能报销吗"
        self.assertEqual(tokenize(text), tokenize(text))

    def test_mixed_text(self):
        tokens = tokenize("C 档系数是 0.6")
        self.assertIn("c", tokens)
        self.assertIn("0.6", tokens)
        self.assertIn("系数", tokens)

    def test_unique_terms(self):
        terms = unique_terms("打车 打车 网约车")
        self.assertIn("打车", terms)
        self.assertEqual(len([t for t in terms if t == "打车"]), 1)


if __name__ == "__main__":
    unittest.main()
