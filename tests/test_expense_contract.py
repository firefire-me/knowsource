"""Persistent receipt verification and reproducible server-owned trip inputs."""
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

from backend.app.demo.expense import ExpenseStore, ExpenseSubmission
from backend.app.demo.task_inputs import prepare_demo_request
from backend.app.runtime.artifacts import ArtifactStore


class ExpenseContractTests(unittest.TestCase):
    def test_same_key_keeps_one_record_across_restart_and_changed_values_conflict(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "expenses.json"
            request = ExpenseSubmission(project="演示", city="杭州", amount_fen=7300,
                                        reason="CSV计算", submission_key="trip-1")
            first = ExpenseStore(path).create(request)
            store = ExpenseStore(path)
            second = store.create(request)
            self.assertEqual(first, second)
            self.assertEqual(len(store.list()), 1)
            self.assertEqual(store.lookup("trip-1")["expense_id"], first["expense_id"])
            self.assertIsNone(store.lookup("missing"))
            with self.assertRaises(HTTPException) as caught:
                store.create(request.model_copy(update={"amount_fen": 7400}))
            self.assertEqual(caught.exception.status_code, 409)

    def test_corrupt_persistence_does_not_erase_submission_history(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "expenses.json"
            path.write_text("{invalid")
            with self.assertRaises(HTTPException) as caught:
                ExpenseStore(path).lookup("trip-1")
            self.assertEqual(caught.exception.status_code, 503)
            self.assertEqual(path.read_text(), "{invalid")

    def test_repeated_demo_requests_keep_same_artifact_and_approval_input(self):
        with tempfile.TemporaryDirectory() as temp:
            store = ArtifactStore(temp)
            request = {"scenario_id": "browser-expense-submit", "planner_mode": "demo"}
            first = prepare_demo_request(request, store)
            second = prepare_demo_request(request, store)
            self.assertEqual(first, second)
            inputs = first["plan"][1]["args"]["input_artifact_ids"]
            self.assertIn(b"7300", store.read_bytes(inputs[0]))
            self.assertEqual(first["plan"][-1]["tool"], "browser_extract")
            self.assertTrue(any(s["tool"] == "browser_click" for s in first["plan"]))
            self.assertEqual(prepare_demo_request({**request, "planner_mode": "llm"}, store),
                             {**request, "planner_mode": "llm"})
