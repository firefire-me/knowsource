from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app.demo.expense import ExpenseStore, ExpenseSubmission, create_expense_router
from backend.app.llm.config import ChatConfig, LLMConfig, SiliconFlowConfig
from backend.app.pipeline.rag import KnowledgeBase
from backend.app.tools.artifacts import FileArtifactStore
from backend.app.tools.browser import BrowserToolManager, _request_allowed
from backend.app.tools.gateway import ToolGateway


def _offline_llm_config() -> LLMConfig:
    return LLMConfig(siliconflow=SiliconFlowConfig(api_key=""), chat=ChatConfig(api_key=""))


class ToolGatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = KnowledgeBase.build(llm_config=_offline_llm_config())

    def test_local_search_returns_retrieval_evidence_not_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gateway = ToolGateway(self.kb, FileArtifactStore(tmp), config={"source_mode": "replay"})
            result = asyncio.run(
                gateway.execute(
                    "local_search",
                    {"question": "一线城市住宿标准是多少", "mode": "hybrid"},
                    {"source_mode": "replay"},
                )
            )
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["output"]["source_mode"], "local")
        trace = result["output"]["retrieval_trace"]
        self.assertIn("reranked", trace)
        self.assertIn("parents", trace)
        self.assertGreater(len(result["evidence"]), 0)
        self.assertNotIn("answer_text", trace)
        self.assertEqual(result["evidence"][0]["source_type"], "local")
        self.assertIn(" > ", result["evidence"][0]["locator"])

    def test_web_search_replay_is_explicitly_marked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "tavily.json"
            fixture.write_text(
                json.dumps(
                    {
                        "queries": {
                            "policy": [
                                {
                                    "title": "Frozen",
                                    "url": "https://example.com/frozen",
                                    "content": "offline replay",
                                    "score": 0.9,
                                }
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            gateway = ToolGateway(
                self.kb,
                FileArtifactStore(Path(tmp) / "artifacts"),
                config={"tavily_replay_path": str(fixture)},
            )
            result = asyncio.run(
                gateway.execute(
                    "web_search",
                    {"query": "policy", "include_domains": [], "max_results": 3, "search_depth": "basic"},
                    {"source_mode": "replay"},
                )
            )
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["output"]["search_mode"], "replay")
        self.assertIn("replay_notice", result["output"])
        self.assertEqual(result["evidence"][0]["metadata"]["search_mode"], "replay")

    def test_web_search_replay_unmatched_or_domain_filtered_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "tavily.json"
            fixture.write_text(
                json.dumps(
                    {
                        "queries": {
                            "policy": [
                                {
                                    "title": "Frozen",
                                    "url": "https://example.com/frozen",
                                    "content": "offline replay",
                                    "score": 0.9,
                                }
                            ]
                        },
                        "default": [
                            {
                                "title": "Must Not Leak",
                                "url": "https://leak.example/default",
                                "content": "default replay must not answer arbitrary queries",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            gateway = ToolGateway(self.kb, FileArtifactStore(Path(tmp) / "artifacts"), config={"tavily_replay_path": str(fixture)})
            unmatched = asyncio.run(
                gateway.execute(
                    "web_search",
                    {"query": "unknown", "include_domains": [], "max_results": 3, "search_depth": "basic"},
                    {"source_mode": "replay"},
                )
            )
            filtered = asyncio.run(
                gateway.execute(
                    "web_search",
                    {"query": "policy", "include_domains": ["other.example"], "max_results": 3, "search_depth": "basic"},
                    {"source_mode": "replay"},
                )
            )
        self.assertEqual(unmatched["status"], "succeeded")
        self.assertEqual(unmatched["output"]["results"], [])
        self.assertEqual(unmatched["evidence"], [])
        self.assertFalse(unmatched["output"]["fixture_matched"])
        self.assertEqual(filtered["output"]["results"], [])
        self.assertEqual(filtered["evidence"], [])

    def test_web_search_live_uses_mocked_tavily_http(self) -> None:
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, limit):
                return json.dumps(
                    {
                        "results": [
                            {
                                "title": "Live Result",
                                "url": "https://example.com/live",
                                "content": "mocked live body",
                                "score": 0.8,
                            }
                        ]
                    }
                ).encode("utf-8")

        captured = {}

        def fake_urlopen(request, timeout):
            captured["body"] = json.loads(request.data.decode("utf-8"))
            captured["headers"] = dict(request.header_items())
            captured["timeout"] = timeout
            return FakeResponse()

        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", fake_urlopen):
            gateway = ToolGateway(
                self.kb,
                FileArtifactStore(tmp),
                config={"tavily_api_key": "test-key", "tavily_timeout": 1.0},
            )
            result = asyncio.run(
                gateway.execute(
                    "web_search",
                    {"query": "live query", "include_domains": ["example.com"], "max_results": 1, "search_depth": "advanced"},
                    {"source_mode": "live"},
                )
            )
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["output"]["search_mode"], "live")
        self.assertEqual(captured["body"]["query"], "live query")
        self.assertEqual(captured["body"]["include_answer"], False)

    def test_python_execute_without_docker_never_uses_host_exec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gateway = ToolGateway(
                self.kb,
                FileArtifactStore(tmp),
                config={"docker_client_factory": lambda: None},
            )
            result = asyncio.run(
                gateway.execute(
                    "python_execute",
                    {"code": "print('must not run on host')", "input_artifact_ids": []},
                    {"approved": True, "source_mode": "replay", "call_key": "py-none"},
                )
            )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"]["code"], "DEPENDENCY_UNAVAILABLE")
        self.assertIn("host execution is forbidden", result["error"]["message"])

    def test_python_execute_approval_hash_mismatch_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FileArtifactStore(tmp)
            gateway = ToolGateway(self.kb, store, config={"docker_client_factory": lambda: None})
            args = {"code": "print('ok')", "input_artifact_ids": []}
            fingerprint = gateway.approval_fingerprint("python_execute", args)
            self.assertIn("code_hash", fingerprint)
            result = asyncio.run(
                gateway.execute(
                    "python_execute",
                    args,
                    {"approved": True, "approval_input_hash": "sha256:wrong", "call_key": "py-bad-approval"},
                )
            )
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["error"]["code"], "APPROVAL_INPUT_MISMATCH")

    def test_python_execute_mock_container_uses_isolation_flags(self) -> None:
        from tests.test_tools_runtime import FakeClient
        calls = {}

        events = []

        with tempfile.TemporaryDirectory() as tmp:
            gateway = ToolGateway(
                self.kb,
                FileArtifactStore(tmp),
                config={"docker_client_factory": lambda: FakeClient(calls), "python_timeout": 3.0},
            )
            result = asyncio.run(
                gateway.execute(
                    "python_execute",
                    {"code": "print('ok')", "input_artifact_ids": []},
                    {
                        "approved": True,
                        "source_mode": "replay",
                        "call_key": "py-mock",
                        "event_callback": lambda event_type, payload: events.append((event_type, payload)),
                    },
                )
            )
        self.assertEqual(result["status"], "succeeded")
        kwargs = calls["kwargs"]
        self.assertTrue(kwargs["network_disabled"])
        self.assertTrue(kwargs["read_only"])
        self.assertEqual(kwargs["cap_drop"], ["ALL"])
        self.assertEqual(kwargs["environment"], {})
        self.assertEqual(kwargs["pids_limit"], 64)
        self.assertIn("/output", kwargs["tmpfs"])
        self.assertNotIn("/output", [getattr(mount, "target", None) for mount in kwargs["mounts"]])
        self.assertIn(("cleanup_started", {"tool": "python_execute", "call_key": "py-mock", "reason": "completed"}), events)

    def test_python_cleanup_error_is_visible_failure(self) -> None:
        from tests.test_tools_runtime import FakeClient, FakeContainer

        class UncleanContainer(FakeContainer):
            def remove(self, force=True):
                raise RuntimeError("remove failed")

        class FakeContainers:
            def create(self, image, **kwargs):
                return UncleanContainer()

        class UncleanClient(FakeClient):
            def __init__(self):
                super().__init__({})
                self.containers = FakeContainers()

        events = []
        with tempfile.TemporaryDirectory() as tmp:
            gateway = ToolGateway(self.kb, FileArtifactStore(tmp), config={"docker_client_factory": lambda: UncleanClient()})
            result = asyncio.run(
                gateway.execute(
                    "python_execute",
                    {"code": "print('ok')", "input_artifact_ids": []},
                    {
                        "approved": True,
                        "call_key": "py-cleanup-fail",
                        "event_callback": lambda event_type, payload: events.append((event_type, payload)),
                    },
                )
            )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"]["code"], "CLEANUP_FAILED")
        self.assertTrue(any(event_type == "cleanup_error" for event_type, _ in events))

    def test_browser_unavailable_returns_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(BrowserToolManager, "available", return_value=False):
            gateway = ToolGateway(self.kb, FileArtifactStore(tmp), config={"browser_base_url": "http://127.0.0.1:8000"})
            result = asyncio.run(
                gateway.execute(
                    "browser_open",
                    {"url": "http://127.0.0.1:8000/demo/expense", "allowed_domains": []},
                    {"browser_base_url": "http://127.0.0.1:8000"},
                )
            )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"]["code"], "DEPENDENCY_UNAVAILABLE")
        self.assertIn("No replay was used", result["error"]["message"])

    def test_browser_policy_does_not_expand_server_whitelist_and_blocks_external_post(self) -> None:
        manager = BrowserToolManager({"browser_allowed_domains": ["example.com"], "browser_base_url": "http://127.0.0.1:8000"})
        policy = manager._policy(["evil.test", "example.com"], {"browser_base_url": "http://127.0.0.1:8000"})
        self.assertEqual(policy["external_domains"], {"example.com"})
        allowed_get, _ = _request_allowed("https://example.com/page", "GET", policy["local_origins"], policy["external_domains"])
        allowed_post, reason = _request_allowed("https://example.com/form", "POST", policy["local_origins"], policy["external_domains"])
        local_post, _ = _request_allowed("http://127.0.0.1:8000/api/demo/expenses", "POST", policy["local_origins"], policy["external_domains"])
        self.assertTrue(allowed_get)
        self.assertFalse(allowed_post)
        self.assertIn("read-only", reason)
        self.assertTrue(local_post)

    def test_unknown_tool_does_not_execute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gateway = ToolGateway(self.kb, FileArtifactStore(tmp), config={})
            result = asyncio.run(gateway.execute("no_such_tool", {"cmd": "date"}, {}))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"]["code"], "UNKNOWN_TOOL")


class ExpenseDemoTests(unittest.TestCase):
    def test_expense_submission_key_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            router = create_expense_router({"data_path": str(Path(tmp) / "expenses.json")})
            self.assertEqual(
                sorted(route.path for route in router.routes),
                ["/api/demo/expenses", "/api/demo/expenses",
                 "/api/demo/expenses/by-submission-key/{submission_key}"],
            )
            store = ExpenseStore(Path(tmp) / "expenses.json")
            payload = {
                "project": "Apollo",
                "city": "杭州",
                "amount_fen": 7300,
                "reason": "客户会议",
                "submission_key": "same-key",
            }
            first = store.create(ExpenseSubmission.model_validate(payload))
            second = store.create(ExpenseSubmission.model_validate(payload))
            self.assertEqual(first["expense_id"], second["expense_id"])
            changed = dict(payload)
            changed["amount_fen"] = 9900
            with self.assertRaises(Exception) as raised:
                store.create(ExpenseSubmission.model_validate(changed))
            self.assertEqual(getattr(raised.exception, "status_code", None), 409)
            self.assertEqual(len(store.list()), 1)


if __name__ == "__main__":
    unittest.main()
