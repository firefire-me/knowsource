import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from backend.app.runtime import Repository, RuntimeRepositoryError


def future_iso(seconds=3600):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def past_iso():
    return "2000-01-01T00:00:00Z"


class RuntimeRepositoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repository(self.tmp.name)
        self.run = self.repo.create_run(
            {
                "request_key": "rk-1",
                "goal": "核对差旅方案",
                "preset": "workflow",
                "planner_mode": "demo",
                "source_mode": "replay",
            }
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_create_run_is_idempotent_and_conflict_is_409(self):
        again = self.repo.create_run(
            {
                "request_key": "rk-1",
                "goal": "核对差旅方案",
                "preset": "workflow",
                "planner_mode": "demo",
                "source_mode": "replay",
            }
        )
        self.assertEqual(again["run_id"], self.run["run_id"])
        with self.assertRaises(RuntimeRepositoryError) as ctx:
            self.repo.create_run({"request_key": "rk-1", "goal": "改了目标"})
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertEqual(ctx.exception.code, "REQUEST_KEY_CONFLICT")

    def test_unknown_run_raises_404(self):
        with self.assertRaises(RuntimeRepositoryError) as ctx:
            self.repo.get_run("run_missing")
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertEqual(ctx.exception.code, "RUN_NOT_FOUND")

    def test_update_run_optimistic_concurrency_and_no_fake_status_event(self):
        run_id = self.run["run_id"]
        created_events = self.repo.list_events(run_id)
        updated = self.repo.update_run(run_id, {"status": "running"}, expected_version=self.run["version"])
        self.assertEqual(updated["status"], "running")
        self.assertEqual(updated["version"], self.run["version"] + 1)
        self.assertEqual(len(self.repo.list_events(run_id)), len(created_events) + 1)

        no_change = self.repo.update_run(run_id, {"status": "running"}, expected_version=updated["version"])
        self.assertEqual(no_change["version"], updated["version"])
        self.assertEqual(len(self.repo.list_events(run_id)), len(created_events) + 1)

        with self.assertRaises(RuntimeRepositoryError) as ctx:
            self.repo.update_run(run_id, {"status": "paused"}, expected_version=1)
        self.assertEqual(ctx.exception.code, "VERSION_CONFLICT")
        self.assertEqual(ctx.exception.status_code, 409)

    def test_events_have_strictly_increasing_seq_and_after_cursor(self):
        run_id = self.run["run_id"]
        e1 = self.repo.append_event(run_id, "custom_one", {"n": 1})
        e2 = self.repo.append_event(run_id, "custom_two", {"n": 2})
        self.assertEqual(e2["seq"], e1["seq"] + 1)
        after = self.repo.list_events(run_id, after=e1["seq"])
        self.assertEqual([event["seq"] for event in after], [e2["seq"]])

    def test_lease_is_atomic_and_recover_interrupted_marks_running(self):
        run_id = self.run["run_id"]
        self.assertTrue(self.repo.acquire_lease(run_id, "owner-a", ttl=30))
        self.assertFalse(self.repo.acquire_lease(run_id, "owner-b", ttl=30))
        self.assertTrue(self.repo.renew_lease(run_id, "owner-a", ttl=30))
        self.assertFalse(self.repo.release_lease(run_id, "owner-b"))
        self.assertTrue(self.repo.release_lease(run_id, "owner-a"))

        running = self.repo.update_run(run_id, {"status": "running"}, expected_version=self.repo.get_run(run_id)["version"])
        self.assertTrue(self.repo.acquire_lease(run_id, "dead-worker", ttl=-1))
        recovered = self.repo.recover_interrupted()
        self.assertEqual([item["run_id"] for item in recovered], [run_id])
        self.assertEqual(self.repo.get_run(run_id)["status"], "interrupted")
        self.assertGreater(self.repo.get_run(run_id)["version"], running["version"])

    def test_evidence_and_tool_calls_are_idempotent_and_redact_secrets(self):
        run_id = self.run["run_id"]
        ev = self.repo.put_evidence(
            run_id,
            {
                "source_type": "local",
                "locator": "policy.md#交通",
                "quote": "市内交通按实报销",
                "metadata": {"api_key": "secret", "page": 1},
            },
        )
        self.assertEqual(ev["metadata"]["api_key"], "[REDACTED]")
        self.assertEqual(self.repo.put_evidence(run_id, {"source_type": "local", "locator": "policy.md#交通", "quote": "市内交通按实报销"})["evidence_id"], ev["evidence_id"])

        call = self.repo.begin_tool_call("call-1", run_id, "step-1", "local_search", {"question": "x", "token": "secret"}, "read")
        self.assertEqual(call["arguments"]["token"], "[REDACTED]")
        done = self.repo.finish_tool_call("call-1", {"status": "succeeded", "output": {"ok": True}})
        self.assertEqual(done["status"], "succeeded")
        repeat = self.repo.finish_tool_call("call-1", {"status": "failed"})
        self.assertEqual(repeat["status"], "succeeded")

    def test_approval_idempotency_version_plan_and_expiry(self):
        run_id = self.run["run_id"]
        approval = self.repo.create_approval(run_id, "step-2", "browser_click", {"target": "submit"}, 0, "ih-1", future_iso())
        again = self.repo.create_approval(run_id, "step-2", "browser_click", {"target": "submit"}, 0, "ih-1", future_iso())
        self.assertEqual(again["approval_id"], approval["approval_id"])
        decided = self.repo.decide_approval(approval["approval_id"], "approve", expected_version=approval["version"])
        self.assertEqual(decided["status"], "approved")
        repeat = self.repo.decide_approval(approval["approval_id"], "approve", expected_version=approval["version"])
        self.assertEqual(repeat["approval_id"], approval["approval_id"])

        approval2 = self.repo.create_approval(run_id, "step-3", "python_execute", {"code": "print(1)"}, 0, "ih-2", future_iso())
        self.repo.update_run(run_id, {"plan_revision": 1}, expected_version=self.repo.get_run(run_id)["version"])
        with self.assertRaises(RuntimeRepositoryError) as ctx:
            self.repo.decide_approval(approval2["approval_id"], "approve", expected_version=approval2["version"])
        self.assertEqual(ctx.exception.code, "APPROVAL_PLAN_CHANGED")

        approval3 = self.repo.create_approval(run_id, "step-4", "browser_click", {"target": "submit"}, 1, "ih-3", past_iso())
        with self.assertRaises(RuntimeRepositoryError) as expired:
            self.repo.decide_approval(approval3["approval_id"], "reject", expected_version=approval3["version"])
        self.assertEqual(expired.exception.code, "APPROVAL_EXPIRED")
        self.assertEqual(self.repo.get_approval(approval3["approval_id"])["status"], "expired")


if __name__ == "__main__":
    unittest.main()
