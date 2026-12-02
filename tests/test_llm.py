"""M4 在线增强层单测：全部 mock HTTP，断网可跑、不发真实请求。

覆盖：
- 配置读取与密钥掩码
- OpenAIEmbedder 协议一致性（形状、L2 归一化、空输入）
- LLMGenerator 角标引用、证据不足、无角标安全拒答
- FallbackGenerator 网络异常 / 在线空答案时降级离线
- 工厂在有无 Key 两种情况下的引擎选择
"""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from backend.app.llm import http_client
from backend.app.llm.config import (
    ChatConfig,
    LLMConfig,
    SiliconFlowConfig,
    load_llm_config,
    mask_key,
)
from backend.app.llm.embedders import OpenAIEmbedder
from backend.app.llm.factory import build_embedder, build_generator
from backend.app.llm.generators import FallbackGenerator, LLMGenerator
from backend.app.llm.http_client import LLMHTTPError
from backend.app.pipeline.embedder import HashingEmbedder
from backend.app.pipeline.generator import ExtractiveGenerator
from backend.app.pipeline.models import Chunk
from backend.app.settings import GeneratorConfig, Settings


def _llm_config(sf_key: str = "", ds_key: str = "") -> LLMConfig:
    if ds_key:
        # 显式 DeepSeek Key：生成侧切直连，向量仍走硅基流动
        chat = ChatConfig(api_key=ds_key, provider="deepseek")
    else:
        # 默认路径：生成与向量共用硅基流动一个 Key
        chat = ChatConfig(api_key=sf_key, provider="siliconflow")
    return LLMConfig(
        siliconflow=SiliconFlowConfig(api_key=sf_key, dim=4),
        chat=chat,
        request_timeout=5.0,
    )


def _chunk(cid: str, text: str, heading: str = "手册 > 小节") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id="d",
        parent_id=cid,
        order=0,
        heading_path=heading,
        text=text,
        token_count=len(text),
        is_parent=True,
    )


class ConfigTest(unittest.TestCase):
    def setUp(self):
        # 配置测试只使用各用例声明的环境，不加载开发者本地密钥。
        patcher = patch("dotenv.load_dotenv", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_mask_key(self):
        self.assertEqual(mask_key(""), "(未配置)")
        self.assertEqual(mask_key("short"), "****")
        self.assertEqual(mask_key("sk-1234567890abcdef"), "sk-1...cdef")

    def test_enabled_flag(self):
        self.assertFalse(SiliconFlowConfig(api_key="").enabled)
        self.assertTrue(SiliconFlowConfig(api_key="sk-x").enabled)

    def test_load_config_single_sf_key_drives_both(self):
        env = {
            "SILICONFLOW_API_KEY": "sk-sf",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = load_llm_config()
        self.assertTrue(cfg.siliconflow.enabled)
        self.assertTrue(cfg.chat.enabled)
        self.assertEqual(cfg.siliconflow.api_key, "sk-sf")
        # 单 Key 路径：生成侧复用同一个硅基流动 Key 与 base_url
        self.assertEqual(cfg.chat.api_key, "sk-sf")
        self.assertEqual(cfg.chat.provider, "siliconflow")
        self.assertEqual(cfg.chat.base_url, cfg.siliconflow.base_url)
        self.assertEqual(cfg.chat.model, "deepseek-ai/DeepSeek-V3.1")

    def test_deepseek_key_overrides_chat_provider(self):
        env = {
            "SILICONFLOW_API_KEY": "sk-sf",
            "DEEPSEEK_API_KEY": "sk-ds",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = load_llm_config()
        # 显式 DeepSeek Key 只覆盖生成侧，向量仍用硅基流动
        self.assertEqual(cfg.siliconflow.api_key, "sk-sf")
        self.assertEqual(cfg.chat.provider, "deepseek")
        self.assertEqual(cfg.chat.api_key, "sk-ds")
        self.assertEqual(cfg.chat.base_url, "https://api.deepseek.com/v1")

    def test_load_config_empty_disables_online(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = load_llm_config()
        self.assertFalse(cfg.siliconflow.enabled)
        self.assertFalse(cfg.chat.enabled)
        self.assertFalse(cfg.any_online)


class OpenAIEmbedderTest(unittest.TestCase):
    def _fake_embeddings(self, url, api_key, payload, timeout):
        # 回显条数，给 4 维向量；验证调用方按 index 排序与归一化
        n = len(payload["input"])
        return {
            "data": [
                {"index": i, "embedding": [float(i + 1), 0.0, 0.0, 1.0]}
                for i in range(n)
            ]
        }

    def test_embed_shape_and_normalize(self):
        emb = OpenAIEmbedder(SiliconFlowConfig(api_key="k", dim=4), timeout=5)
        with patch.object(http_client, "post_json", side_effect=self._fake_embeddings):
            matrix = emb.embed(["a", "b"])
        self.assertEqual(matrix.shape, (2, 4))
        # 每行 L2 归一化后模长为 1
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), [1.0, 1.0])

    def test_embed_one_matches_protocol(self):
        emb = OpenAIEmbedder(SiliconFlowConfig(api_key="k", dim=4), timeout=5)
        with patch.object(http_client, "post_json", side_effect=self._fake_embeddings):
            vec = emb.embed_one("a")
        self.assertEqual(vec.shape, (4,))

    def test_empty_input_no_http(self):
        emb = OpenAIEmbedder(SiliconFlowConfig(api_key="k", dim=4), timeout=5)
        with patch.object(http_client, "post_json") as mocked:
            matrix = emb.embed([])
        mocked.assert_not_called()
        self.assertEqual(matrix.shape, (0, 4))

    def test_malformed_response_raises(self):
        emb = OpenAIEmbedder(SiliconFlowConfig(api_key="k", dim=4), timeout=5)
        with patch.object(http_client, "post_json", return_value={"unexpected": 1}):
            with self.assertRaises(LLMHTTPError):
                emb.embed(["a"])


class LLMGeneratorTest(unittest.TestCase):
    def setUp(self):
        self.parents = [
            _chunk("d::p1", "员工夜间打车可凭发票报销。", "差旅 > 夜间打车"),
            _chunk("d::p2", "餐费每人每天不超过一百元。", "差旅 > 餐费"),
        ]
        self.retrieval = SimpleNamespace(parents=self.parents)
        self.plan = SimpleNamespace(original="夜间打车能报销吗", tokens=("夜间", "打车"))
        self.gen = LLMGenerator(
            ChatConfig(api_key="k", provider="deepseek"),
            timeout=5,
            max_evidence_sentences=3,
        )

    def test_mode_follows_provider(self):
        gen_sf = LLMGenerator(
            ChatConfig(api_key="k", provider="siliconflow"),
            timeout=5,
            max_evidence_sentences=3,
        )
        self.assertEqual(gen_sf.mode, "llm-siliconflow")
        self.assertEqual(self.gen.mode, "llm-deepseek")

    def test_citation_built_from_marks(self):
        fake = {"choices": [{"message": {"content": "夜间打车可凭发票报销 [1]"}}]}
        with patch.object(http_client, "post_json", return_value=fake):
            answer = self.gen.generate(self.plan, self.retrieval)
        self.assertEqual(answer.mode, "llm-deepseek")
        self.assertEqual(len(answer.citations), 1)
        self.assertEqual(answer.citations[0].parent_id, "d::p1")
        self.assertIn("[1]", answer.text)

    def test_insufficient_evidence_returns_empty(self):
        fake = {"choices": [{"message": {"content": "INSUFFICIENT_EVIDENCE"}}]}
        with patch.object(http_client, "post_json", return_value=fake):
            answer = self.gen.generate(self.plan, self.retrieval)
        self.assertEqual(answer.text, "")
        self.assertEqual(answer.citations, ())

    def test_no_citation_mark_is_rejected(self):
        # LLM 给了答案但没标角标：无来源不放行，返回空交给 no_evidence 闸门
        fake = {"choices": [{"message": {"content": "应该可以报销吧"}}]}
        with patch.object(http_client, "post_json", return_value=fake):
            answer = self.gen.generate(self.plan, self.retrieval)
        self.assertEqual(answer.citations, ())
        self.assertEqual(answer.text, "")

    def test_http_error_propagates(self):
        with patch.object(
            http_client, "post_json", side_effect=LLMHTTPError("网络不可达")
        ):
            with self.assertRaises(LLMHTTPError):
                self.gen.generate(self.plan, self.retrieval)


class FallbackGeneratorTest(unittest.TestCase):
    def setUp(self):
        self.parents = [_chunk("d::p1", "员工夜间打车可凭发票报销。")]
        self.retrieval = SimpleNamespace(parents=self.parents)
        self.plan = SimpleNamespace(original="夜间打车能报销吗", tokens=("夜间", "打车"))
        self.extractive = ExtractiveGenerator(GeneratorConfig(), 3)
        self.llm = LLMGenerator(
            ChatConfig(api_key="k", provider="deepseek"),
            timeout=5,
            max_evidence_sentences=3,
        )
        self.fb = FallbackGenerator(self.llm, self.extractive)

    def test_http_failure_degrades_to_offline(self):
        with patch.object(
            http_client, "post_json", side_effect=LLMHTTPError("超时")
        ):
            answer = self.fb.generate(self.plan, self.retrieval)
        self.assertEqual(answer.mode, "offline")
        self.assertNotEqual(answer.fallback_reason, "")
        self.assertIn("夜间打车", answer.text)

    def test_online_empty_degrades_to_offline(self):
        fake = {"choices": [{"message": {"content": "INSUFFICIENT_EVIDENCE"}}]}
        with patch.object(http_client, "post_json", return_value=fake):
            answer = self.fb.generate(self.plan, self.retrieval)
        self.assertEqual(answer.mode, "offline")
        self.assertEqual(answer.fallback_reason, "llm_returned_empty")

    def test_online_success_used_directly(self):
        fake = {"choices": [{"message": {"content": "夜间打车可报销 [1]"}}]}
        with patch.object(http_client, "post_json", return_value=fake):
            answer = self.fb.generate(self.plan, self.retrieval)
        self.assertEqual(answer.mode, "llm-deepseek")
        self.assertEqual(answer.fallback_reason, "")


class FactoryTest(unittest.TestCase):
    def test_offline_when_no_key(self):
        settings = Settings()
        cfg = _llm_config()
        embedder, emb_mode = build_embedder(cfg, settings)
        generator, gen_mode = build_generator(cfg, settings)
        self.assertIsInstance(embedder, HashingEmbedder)
        self.assertEqual(emb_mode, "hashing")
        self.assertIsInstance(generator, ExtractiveGenerator)
        self.assertEqual(gen_mode, "offline")

    def test_online_when_sf_key_present(self):
        settings = Settings()
        cfg = _llm_config(sf_key="sk-sf")
        embedder, emb_mode = build_embedder(cfg, settings)
        generator, gen_mode = build_generator(cfg, settings)
        self.assertIsInstance(embedder, OpenAIEmbedder)
        self.assertEqual(emb_mode, "bge-m3")
        self.assertIsInstance(generator, FallbackGenerator)
        # 单 Key 路径：生成侧标记为硅基流动
        self.assertEqual(gen_mode, "llm-siliconflow")

    def test_deepseek_key_overrides_generator_mode(self):
        settings = Settings()
        cfg = _llm_config(sf_key="sk-sf", ds_key="sk-ds")
        _, gen_mode = build_generator(cfg, settings)
        self.assertEqual(gen_mode, "llm-deepseek")


if __name__ == "__main__":
    unittest.main()
