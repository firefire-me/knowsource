import asyncio
import tempfile
import unittest

from backend.app.runtime import ArtifactStore, Repository, RuntimeManager, RuntimeManagerConfig, RuntimeRepositoryError
from backend.app.runtime.manager import _canonical_hash


class MockPipeline:
    def answer(self, question):
        class Trace:
            def to_dict(self):
                return {"answer_text": f"answer:{question}", "rejected": False}
        return Trace()


class MockGateway:
    def __init__(self):
        self.calls = []
        self.delay = 0.0
        self.fail_tools = set()
        self.active = 0
        self.max_active = 0
        self.last_context = {}

    def capabilities(self):
        return [
            {"name": "local_search", "ready": True, "status": "ready", "effect_type": "read_only"},
            {"name": "web_search", "ready": True, "status": "ready", "effect_type": "read_only"},
            {"name": "python_execute", "ready": True, "status": "ready", "effect_type": "requires_approval"},
            {"name": "browser_open", "ready": True, "status": "ready", "effect_type": "read_only"},
            {"name": "browser_observe", "ready": True, "status": "ready", "effect_type": "read_only"},
            {"name": "browser_fill", "ready": True, "status": "ready", "effect_type": "requires_approval"},
            {"name": "browser_click", "ready": True, "status": "ready", "effect_type": "requires_approval"},
            {"name": "browser_extract", "ready": True, "status": "ready", "effect_type": "read_only"},
        ]

    def spec(self, name):
        effects = {
            "local_search": "read_only",
            "web_search": "read_only",
            "python_execute": "requires_approval",
            "browser_open": "read_only",
            "browser_observe": "read_only",
            "browser_fill": "requires_approval",
            "browser_click": "requires_approval",
            "browser_extract": "read_only",
        }
        return {"name": name, "effect_type": effects.get(name, "read_only")}

    def approval_fingerprint(self, name, args):
        return {"tool": name, "args": args, "image_fingerprint": {"image_id": "sha256:test-image"}}

    async def execute(self, name, args, context):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.last_context = dict(context)
        self.calls.append((name, args, dict(context)))
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if name in self.fail_tools:
                return {"status": "failed", "output": {}, "evidence": [], "artifact_ids": [], "error": {"code": "MOCK_FAILED", "message": name, "retryable": False}}
            if name == "local_search":
                agent = context.get("step_id", "")
                return {
                    "status": "succeeded",
                    "output": {"retrieval_trace": {"question": args.get("question")}},
                    "evidence": [
                        {
                            "source_type": "local",
                            "locator": f"policy#{agent}",
                            "quote": f"本地制度证据 {agent}",
                            "content_hash": f"sha256:local-{agent}",
                            "retrieved_at": "2026-12-02T00:00:00Z",
                            "metadata": {"request_key": "keep", "api_key": "hide"},
                        }
                    ],
                    "artifact_ids": [],
                }
            if name == "web_search":
                return {
                    "status": "succeeded",
                    "output": {"results": [{"url": "https://example.test", "content": "网页证据"}], "query": args.get("query")},
                    "evidence": [
                        {
                            "source_type": "web",
                            "locator": "https://example.test",
                            "quote": f"网页证据 {args.get('query')}",
                            "content_hash": "sha256:web",
                            "retrieved_at": "2026-12-02T00:00:00Z",
                            "metadata": {"query": args.get("query")},
                        }
                    ],
                    "artifact_ids": [],
                }
            if name == "python_execute":
                if not context.get("approved"):
                    raise AssertionError("python_execute must only run after approval")
                expected = _canonical_hash(self.approval_fingerprint(name, args))
                if context.get("approval_input_hash") != expected:
                    raise AssertionError("approval_input_hash mismatch")
                return {"status": "succeeded", "output": {"stdout": '{"amount_fen": 123456}', "amount_fen": 123456}, "evidence": [], "artifact_ids": []}
            if name == "browser_open":
                return {"status": "succeeded", "output": {"session_id": "br1", "state": "agent_control", "observation_id": "obs1", "url": args.get("url")}, "evidence": [], "artifact_ids": []}
            if name == "browser_observe":
                return {"status": "succeeded", "output": {"session_id": args.get("session_id"), "state": "agent_control", "observation_id": "obs2", "url": "http://local/demo/expense"}, "evidence": [], "artifact_ids": []}
            if name == "browser_fill":
                return {"status": "succeeded", "output": {"session_id": args.get("session_id"), "state": "agent_control", "observation_id": "obs_fill", "url": "http://local/demo/expense"}, "evidence": [], "artifact_ids": []}
            if name == "browser_click":
                return {"status": "succeeded", "output": {"session_id": args.get("session_id"), "state": "agent_control", "observation_id": "obs_submit", "url": "http://local/demo/expense", "submission_key": "sub"}, "evidence": [], "artifact_ids": []}
            return {"status": "succeeded", "output": {}, "evidence": [], "artifact_ids": []}
        finally:
            self.active -= 1


class RuntimeEngineTest(unittest.IsolatedAsyncioTestCase):
    async def make_manager(self, root, gateway=None, **cfg):
        repo = Repository(root)
        artifacts = ArtifactStore(root + "/artifacts")
        manager = RuntimeManager(repo, MockPipeline(), gateway or MockGateway(), artifacts, RuntimeManagerConfig(browser_base_url="http://127.0.0.1:5173", **cfg))
        await manager.start()
        return manager

    async def wait_status(self, repo, run_id, statuses, timeout=4):
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            run = repo.get_run(run_id)
            if run["status"] in statuses:
                return run
            await asyncio.sleep(0.03)
        return repo.get_run(run_id)

    async def test_real_graph_saver_history_workflow(self):
        tmp = tempfile.TemporaryDirectory()
        manager = await self.make_manager(tmp.name)
        try:
            run = await manager.submit({"request_key": "wf", "goal": "查制度", "preset": "workflow", "planner_mode": "demo", "source_mode": "replay"})
            done = await self.wait_status(manager.repository, run["run_id"], {"completed", "failed"})
            self.assertEqual(done["status"], "completed")
            detail = manager.get_detail(run["run_id"])
            self.assertGreaterEqual(len(detail["checkpoints"]), 2)
            self.assertEqual(detail["graph_runtime"]["checkpointer_type"], "AsyncSqliteSaver")
            self.assertEqual(detail["budget"]["used"]["tool_calls"], 1)
            self.assertEqual(detail["evidence"][0]["metadata"]["request_key"], "keep")
            self.assertEqual(detail["evidence"][0]["metadata"]["api_key"], "[REDACTED]")
            self.assertIsInstance(detail["result"]["artifacts"], list)
        finally:
            await manager.close()
            tmp.cleanup()

    async def test_restart_approval_resume_reuses_completed_read_tool(self):
        tmp = tempfile.TemporaryDirectory()
        gateway1 = MockGateway()
        manager1 = await self.make_manager(tmp.name, gateway1)
        run = await manager1.submit({"request_key": "py", "goal": "计算", "preset": "plan_execute", "planner_mode": "demo", "source_mode": "replay", "scenario_id": "python-approval-approve"})
        waiting = await self.wait_status(manager1.repository, run["run_id"], {"waiting_input", "failed"})
        self.assertEqual(waiting["status"], "waiting_input")
        local_calls_before = len([c for c in gateway1.calls if c[0] == "local_search"])
        approval = manager1.get_detail(run["run_id"])["approvals"][0]
        self.assertEqual(approval["input_hash"], _canonical_hash(gateway1.approval_fingerprint("python_execute", approval["arguments"])))
        await manager1.close()

        gateway2 = MockGateway()
        manager2 = await self.make_manager(tmp.name, gateway2)
        try:
            self.assertEqual(manager2.repository.get_run(run["run_id"])["status"], "waiting_input")
            await manager2.decide(approval["approval_id"], "approve", approval["version"])
            done = await self.wait_status(manager2.repository, run["run_id"], {"completed", "failed"})
            self.assertEqual(done["status"], "completed")
            self.assertEqual(len([c for c in gateway2.calls if c[0] == "local_search"]), 0)
            self.assertEqual(local_calls_before, 1)
            self.assertEqual(len([c for c in gateway2.calls if c[0] == "python_execute"]), 1)
            py_calls = [call for call in manager2.repository.list_tool_calls(run["run_id"]) if call["tool_name"] == "python_execute"]
            self.assertEqual(len(py_calls), 1)
            self.assertEqual(py_calls[0]["status"], "succeeded")
        finally:
            await manager2.close()
            tmp.cleanup()

    async def test_reject_and_edit_do_not_create_effect_ledger_before_approval(self):
        tmp = tempfile.TemporaryDirectory()
        manager = await self.make_manager(tmp.name)
        try:
            run = await manager.submit({"request_key": "reject", "goal": "计算", "preset": "plan_execute", "planner_mode": "demo", "source_mode": "replay", "scenario_id": "python-approval-reject"})
            await self.wait_status(manager.repository, run["run_id"], {"waiting_input"})
            approval = manager.get_detail(run["run_id"])["approvals"][0]
            self.assertFalse([c for c in manager.repository.list_tool_calls(run["run_id"]) if c["tool_name"] == "python_execute"])
            await manager.decide(approval["approval_id"], "reject", approval["version"], note="no")
            failed = await self.wait_status(manager.repository, run["run_id"], {"failed"})
            self.assertEqual(failed["error"]["code"], "APPROVAL_REJECTED")

            run2 = await manager.submit({"request_key": "edit", "goal": "计算", "preset": "plan_execute", "planner_mode": "demo", "source_mode": "replay", "scenario_id": "python-approval-edit"})
            await self.wait_status(manager.repository, run2["run_id"], {"waiting_input"})
            approval2 = manager.get_detail(run2["run_id"])["approvals"][0]
            await manager.decide(approval2["approval_id"], "edit", approval2["version"], edited_input={"code": "print(2)", "input_artifact_ids": []})
            await manager.resume(run2["run_id"])
            await self.wait_status(manager.repository, run2["run_id"], {"waiting_input"})
            approvals = manager.repository.list_approvals(run2["run_id"])
            self.assertEqual(approvals[0]["status"], "edited")
            self.assertGreaterEqual(len(approvals), 2)
            self.assertNotEqual(approvals[0]["input_hash"], approvals[-1]["input_hash"])
        finally:
            await manager.close()
            tmp.cleanup()

    async def test_budget_lease_and_pause_release_without_unknown_effect(self):
        tmp = tempfile.TemporaryDirectory()
        gateway = MockGateway()
        gateway.delay = 0.5
        manager = await self.make_manager(tmp.name, gateway)
        try:
            run = await manager.submit({"request_key": "pause", "goal": "慢检索", "preset": "workflow", "planner_mode": "demo", "source_mode": "replay"})
            await asyncio.sleep(0.05)
            paused = await manager.pause(run["run_id"])
            self.assertIn(paused["status"], {"paused", "waiting_input"})
            self.assertTrue(manager.repository.acquire_lease(run["run_id"], "other", ttl=1))
            self.assertFalse([c for c in manager.repository.list_tool_calls(run["run_id"]) if c["status"] == "unknown_effect"])

            run2 = await manager.submit({"request_key": "budget", "goal": "需要补搜", "preset": "react", "planner_mode": "demo", "source_mode": "replay", "scenario_id": "web-supplement-transport", "budget": {"max_tool_calls": 1}})
            done = await self.wait_status(manager.repository, run2["run_id"], {"failed", "completed"})
            self.assertEqual(done["status"], "failed")
            self.assertEqual(done["error"]["code"], "BUDGET_EXHAUSTED")
        finally:
            await manager.close()
            tmp.cleanup()

    async def test_multi_agent_child_graph_namespaces_and_failure_not_completed(self):
        tmp = tempfile.TemporaryDirectory()
        gateway = MockGateway()
        gateway.delay = 0.1
        manager = await self.make_manager(tmp.name, gateway)
        try:
            run = await manager.submit({"request_key": "ma", "goal": "多源核对", "preset": "multi_agent", "planner_mode": "demo", "source_mode": "replay"})
            done = await self.wait_status(manager.repository, run["run_id"], {"completed", "failed"})
            self.assertEqual(done["status"], "completed")
            detail = manager.get_detail(run["run_id"])
            namespaces = {ckpt["namespace"] for ckpt in detail["checkpoints"]}
            self.assertIn("multi_agent/local_agent", namespaces)
            self.assertIn("multi_agent/web_agent", namespaces)
            self.assertLessEqual(gateway.max_active, 2)
            self.assertEqual({ev["source_type"] for ev in detail["evidence"]}, {"local", "web"})
        finally:
            await manager.close()
            tmp.cleanup()

        tmp2 = tempfile.TemporaryDirectory()
        fail_gateway = MockGateway()
        fail_gateway.fail_tools.add("web_search")
        manager2 = await self.make_manager(tmp2.name, fail_gateway)
        try:
            run2 = await manager2.submit({"request_key": "fail", "goal": "网页失败", "preset": "plan_execute", "planner_mode": "demo", "source_mode": "replay", "scenario_id": "web-supplement-transport"})
            failed = await self.wait_status(manager2.repository, run2["run_id"], {"completed", "failed"})
            self.assertEqual(failed["status"], "failed")
        finally:
            await manager2.close()
            tmp2.cleanup()

    async def test_reconcile_requires_external_readback(self):
        tmp = tempfile.TemporaryDirectory()
        lookup_rows = {"sub-1": {"submission_key": "sub-1", "expense_id": "EXP-1"}}
        manager = await self.make_manager(tmp.name, expense_lookup=lambda key: lookup_rows.get(key))
        try:
            run = manager.repository.create_run({"request_key": "unk", "goal": "未知提交", "preset": "plan_execute", "planner_mode": "demo", "source_mode": "replay"})
            manager.repository.begin_tool_call("call_unknown", run["run_id"], "s1", "browser_click", {"target": {"name": "提交申请"}, "submission_key": "sub-1"}, "requires_approval")
            manager.repository.finish_tool_call("call_unknown", {"status": "unknown_effect", "output": {"submission_key": "sub-1"}, "evidence": [], "artifact_ids": []})
            with self.assertRaises(RuntimeRepositoryError):
                await manager.resume(run["run_id"])
            detail = await manager.reconcile(run["run_id"], "call_unknown", "confirmed")
            self.assertFalse(detail["reconciliation_required"])
            self.assertEqual(manager.repository.get_tool_call("call_unknown")["status"], "succeeded")
        finally:
            await manager.close()
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
