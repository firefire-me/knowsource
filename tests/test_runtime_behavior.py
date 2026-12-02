import asyncio
import tempfile
import unittest

from backend.app.runtime import ArtifactStore, Repository, RuntimeManager, RuntimeManagerConfig
from tests.test_runtime_engine import MockGateway, MockPipeline


class RuntimeBehaviorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.repo = Repository(self.temp.name)
        self.gateway = MockGateway()
        self.manager = RuntimeManager(self.repo, MockPipeline(), self.gateway,
            ArtifactStore(self.temp.name + "/artifacts"), RuntimeManagerConfig())
        await self.manager.start()

    async def asyncTearDown(self):
        await self.manager.close()
        self.temp.cleanup()

    async def wait(self, run_id, states):
        async with asyncio.timeout(8):
            while True:
                run = self.repo.get_run(run_id)
                if run["status"] in states:
                    return run
                await asyncio.sleep(.01)

    async def test_approval_arriving_before_interrupt_cleanup_still_resumes(self):
        original = self.manager._sync_checkpoints
        async def delayed(run_id, *args, **kwargs):
            await original(run_id, *args, **kwargs)
            if self.repo.get_run(run_id)["status"] == "waiting_input":
                await asyncio.sleep(.15)
        self.manager._sync_checkpoints = delayed
        run = await self.manager.submit({"goal": "计算", "preset": "plan_execute",
            "request_key": "race", "plan": [
                {"id": "calculate", "tool": "python_execute", "args": {"code": "print(7)", "input_artifact_ids": []}}
            ]})
        await self.wait(run["run_id"], {"waiting_input"})
        self.assertFalse(self.manager._tasks[run["run_id"]].done())
        approval = self.repo.list_approvals(run["run_id"])[0]
        await self.manager.decide(approval["approval_id"], "approve", approval["version"])
        final = await self.wait(run["run_id"], {"completed", "failed"})
        self.assertEqual(final["status"], "completed", final.get("error"))
        self.assertEqual(len(self.repo.list_tool_calls(run["run_id"])), 1)

    async def test_child_decisions_receive_only_their_own_evidence(self):
        run = await self.manager.submit({"goal": "比较交通高铁政策和机场票价冲突", "preset": "multi_agent",
                                        "request_key": "private"})
        final = await self.wait(run["run_id"], {"completed", "failed"})
        self.assertEqual(final["status"], "completed", final.get("error"))
        detail = self.manager.get_detail(run["run_id"])
        owners = {ev["evidence_id"]: ev["metadata"]["agent_id"] for ev in detail["evidence"]}
        decisions = [e for e in self.repo.list_events(run["run_id"]) if e["type"] == "agent_decision"]
        self.assertEqual({e["agent_id"] for e in decisions}, {"local_agent", "web_agent"})
        for event in decisions:
            self.assertTrue(all(owners[i] == event["agent_id"]
                                for i in event["payload"]["private_evidence_ids"]))
        self.assertGreater(len(detail["tool_calls"]), 2)

    async def test_missing_dependency_fails_before_any_tool_is_dispatched(self):
        run = await self.manager.submit({"goal": "无效计划", "preset": "plan_execute", "request_key": "invalid",
            "plan": [{"id": "read", "tool": "local_search", "args": {"question": "制度"},
                      "depends_on": ["missing"]}]})
        final = await self.wait(run["run_id"], {"completed", "failed"})
        self.assertEqual(final["status"], "failed")
        self.assertEqual(final["error"]["code"], "INVALID_PLAN")
        self.assertFalse(self.gateway.calls)
