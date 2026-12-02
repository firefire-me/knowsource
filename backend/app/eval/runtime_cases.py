"""M7 runtime acceptance case catalog.

The runtime/planner never imports this module.  It is evaluator-only and keeps
the expected assertions outside executable runtime code.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUNTIME_EVAL_SET = PROJECT_ROOT / "data" / "runtime_eval_set.json"


@dataclass(frozen=True)
class RuntimeAcceptanceCase:
    id: str
    title: str
    request: dict[str, Any]
    frozen_observation: dict[str, Any]
    assertions: tuple[str, ...]


CASE_ASSERTIONS: dict[str, tuple[str, ...]] = {
    "cross_doc_policy": (
        "run_completed",
        "local_evidence_from_policy_and_handbook",
        "result_cites_evidence",
    ),
    "policy_csv_computation": (
        "approval_requested",
        "python_executed_after_approval",
        "calculation_amount_and_artifact",
    ),
    "web_supplement": (
        "run_completed",
        "web_evidence_present",
        "local_and_web_evidence_present",
    ),
    "web_empty": (
        "run_completed",
        "web_call_made",
        "web_empty_recorded",
        "react_stopped_no_new_evidence",
    ),
    "repeated_search_dedup": (
        "run_completed",
        "repeated_web_calls_made",
        "web_evidence_deduplicated",
    ),
    "isolated_child_branch_conflict": (
        "run_completed",
        "subagent_events_recorded",
        "conflicting_evidence_preserved",
    ),
    "python_timeout": (
        "approval_requested",
        "python_timeout_reported",
        "python_cleanup_events_recorded",
    ),
    "python_host_network_denial": (
        "approval_requested",
        "python_security_denied",
    ),
    "waiting_approval_restart": (
        "waited_for_approval_before_restart",
        "completed_after_restart_approval",
        "durable_checkpointer_configured",
        "python_not_duplicated",
    ),
    "duplicate_approval": (
        "single_approval_record",
        "duplicate_approval_idempotent",
        "python_not_duplicated",
    ),
    "changed_form_stale_target": (
        "approval_requested",
        "stale_observation_rejected",
        "no_submit_after_stale_target",
    ),
    "unknown_effect_reconciliation": (
        "approval_requested",
        "unknown_effect_recorded",
        "resume_blocked_until_reconcile",
        "external_expense_lookup_confirmed",
        "reconcile_confirmed_without_duplicate",
    ),
}


def load_runtime_cases(path: str | Path | None = None, case_ids: list[str] | tuple[str, ...] | None = None) -> list[RuntimeAcceptanceCase]:
    source = Path(path) if path else DEFAULT_RUNTIME_EVAL_SET
    data = json.loads(source.read_text(encoding="utf-8"))
    selected = set(case_ids or [])
    cases: list[RuntimeAcceptanceCase] = []
    for raw in data.get("cases", []):
        case_id = raw["id"]
        if selected and case_id not in selected:
            continue
        if case_id not in CASE_ASSERTIONS:
            raise ValueError(f"Runtime acceptance case has no evaluator assertions: {case_id}")
        cases.append(
            RuntimeAcceptanceCase(
                id=case_id,
                title=raw["title"],
                request=dict(raw["request"]),
                frozen_observation=dict(raw.get("frozen_observation") or {}),
                assertions=CASE_ASSERTIONS[case_id],
            )
        )
    missing = selected - {case.id for case in cases}
    if missing:
        raise ValueError(f"Unknown runtime acceptance case id(s): {sorted(missing)}")
    return cases


def runtime_input_fingerprint(cases: list[RuntimeAcceptanceCase]) -> str:
    payload = [
        {
            "id": case.id,
            "request": case.request,
            "frozen_observation": case.frozen_observation,
        }
        for case in cases
    ]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + sha256(raw).hexdigest()
