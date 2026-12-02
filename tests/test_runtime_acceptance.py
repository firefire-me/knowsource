import json
import tempfile
import unittest
from pathlib import Path

from backend.app.eval.runtime_cases import load_runtime_cases, runtime_input_fingerprint
from backend.app.eval.runtime_eval import run_runtime_evaluation


class RuntimeAcceptanceEvalTest(unittest.IsolatedAsyncioTestCase):
    async def test_offline_runtime_acceptance_covers_all_twelve_design_cases(self):
        result = await run_runtime_evaluation(mode="offline", timeout_seconds=120)

        self.assertEqual(result["total"], 12)
        self.assertEqual(result["passed"], 12)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(len(result["rows"]), 12)
        self.assertTrue(result["input_fingerprint"].startswith("sha256:"))
        self.assertFalse(result["validity"]["actual_docker"])
        self.assertFalse(result["validity"]["actual_browser"])
        self.assertEqual({row["status"] for row in result["rows"]}, {"passed"})

    async def test_export_and_unknown_effect_reconcile_are_evidence_backed(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_path = Path(tmp) / "runtime-acceptance.json"
            result = await run_runtime_evaluation(
                mode="offline",
                case_ids=["unknown_effect_reconciliation"],
                export_path=export_path,
                timeout_seconds=30,
            )

            self.assertTrue(export_path.is_file())
            exported = json.loads(export_path.read_text(encoding="utf-8"))
            self.assertEqual(exported["input_fingerprint"], result["input_fingerprint"])
            row = result["rows"][0]
            self.assertEqual(row["status"], "passed")
            self.assertTrue(row["details"]["unknown_effect_seen"])
            self.assertEqual(row["details"]["resume_blocked"]["code"], "RECONCILIATION_REQUIRED")
            self.assertEqual(row["details"]["expense_insert_count"], 1)
            self.assertTrue(row["details"]["expense_records"][0]["expense_id"].startswith("EXP-RUNTIME-"))

    def test_case_fingerprint_uses_inputs_not_runtime_outputs(self):
        cases = load_runtime_cases(case_ids=["cross_doc_policy", "web_empty"])
        first = runtime_input_fingerprint(cases)
        second = runtime_input_fingerprint(cases)
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("sha256:"))


if __name__ == "__main__":
    unittest.main()
