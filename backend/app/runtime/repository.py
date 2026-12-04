"""KnowSource M1 SQLite 运行时仓库。"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .config import DEFAULT_BUDGET, RUN_STATUSES
from .models import (
    RuntimeRepositoryError,
    dumps_json,
    fingerprint,
    loads_json,
    parse_utc,
    sanitize_json,
    utc_now,
)

SCHEMA_VERSION = 2


class Repository:
    """每次操作使用独立 SQLite connection 的运行时账本。"""

    def __init__(self, root_dir: str | Path, busy_timeout_ms: int = 5000):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / "app.db"
        self.busy_timeout_ms = busy_timeout_ms
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=self.busy_timeout_ms / 1000, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def _initialize(self) -> None:
        with closing(self._connect()) as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            user_version = int(con.execute("PRAGMA user_version").fetchone()[0])
            if user_version > SCHEMA_VERSION:
                raise RuntimeRepositoryError("SCHEMA_TOO_NEW", "SQLite schema 版本高于当前代码", 500)
            con.execute("BEGIN IMMEDIATE")
            try:
                self._create_schema(con)
                con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                con.execute(
                    "INSERT OR REPLACE INTO runtime_meta(key,value) VALUES('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
                con.commit()
            except Exception:
                con.rollback()
                raise

    def _create_schema(self, con: sqlite3.Connection) -> None:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS runtime_meta(
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs(
                run_id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                request_key TEXT NOT NULL UNIQUE,
                request_fingerprint TEXT NOT NULL,
                goal TEXT NOT NULL,
                preset TEXT NOT NULL,
                planner_mode TEXT NOT NULL,
                source_mode TEXT NOT NULL,
                scenario_id TEXT,
                status TEXT NOT NULL,
                version INTEGER NOT NULL,
                plan_revision INTEGER NOT NULL,
                plan_json TEXT NOT NULL,
                budget_json TEXT NOT NULL,
                result_json TEXT,
                error_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                lease_owner TEXT,
                lease_expires_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_runs_status_updated ON runs(status, updated_at DESC);
            CREATE TABLE IF NOT EXISTS events(
                run_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                event_id TEXT NOT NULL UNIQUE,
                step_id TEXT,
                agent_id TEXT,
                type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                PRIMARY KEY(run_id, seq),
                FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS evidence(
                evidence_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                source_type TEXT NOT NULL,
                locator TEXT NOT NULL,
                quote TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                retrieved_at TEXT NOT NULL,
                snapshot_id TEXT,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_evidence_run ON evidence(run_id, created_at);
            CREATE TABLE IF NOT EXISTS tool_calls(
                call_key TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                step_id TEXT,
                tool_name TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                arguments_hash TEXT NOT NULL,
                effect_type TEXT NOT NULL,
                status TEXT NOT NULL,
                result_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_tool_calls_run ON tool_calls(run_id, created_at);
            CREATE TABLE IF NOT EXISTS approvals(
                approval_id TEXT PRIMARY KEY,
                approval_key TEXT NOT NULL UNIQUE,
                run_id TEXT NOT NULL,
                step_id TEXT,
                tool_name TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                plan_revision INTEGER NOT NULL,
                input_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                decision TEXT,
                edited_input_json TEXT,
                note TEXT,
                expires_at TEXT NOT NULL,
                version INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_approvals_run ON approvals(run_id, created_at);
            CREATE TABLE IF NOT EXISTS checkpoint_refs(
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                namespace TEXT NOT NULL,
                checkpoint_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_checkpoint_refs_run ON checkpoint_refs(run_id, created_at);
            CREATE TABLE IF NOT EXISTS browser_sessions(
                session_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                control_state TEXT NOT NULL,
                observation_id TEXT,
                url TEXT,
                metadata_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_browser_sessions_run ON browser_sessions(run_id, updated_at);
            """
        )

    def _begin(self, con: sqlite3.Connection) -> None:
        con.execute("BEGIN IMMEDIATE")

    def _require_run_row(self, con: sqlite3.Connection, run_id: str) -> sqlite3.Row:
        row = con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise RuntimeRepositoryError("RUN_NOT_FOUND", "Run 不存在", 404, run_id=run_id)
        return row

    def _budget_for_api(self, budget: dict[str, Any]) -> dict[str, Any]:
        budget = dict(budget or {})
        used = dict(budget.get("used") or {})
        for key in ("model_steps", "tool_calls", "search_rounds", "tokens", "active_seconds"):
            used.setdefault(key, budget.get(key, 0))
            budget[key] = used[key]
        budget["used"] = used
        return budget

    def _budget_for_storage(self, budget: dict[str, Any]) -> dict[str, Any]:
        budget = dict(budget or {})
        used = dict(budget.pop("used", {}) or {})
        for key in ("model_steps", "tool_calls", "search_rounds", "tokens", "active_seconds"):
            budget[key] = used.get(key, budget.get(key, 0))
        return budget

    def _row_to_run(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": row["run_id"],
            "thread_id": row["thread_id"],
            "request_key": row["request_key"],
            "goal": row["goal"],
            "preset": row["preset"],
            "planner_mode": row["planner_mode"],
            "source_mode": row["source_mode"],
            "scenario_id": row["scenario_id"],
            "status": row["status"],
            "version": row["version"],
            "plan_revision": row["plan_revision"],
            "plan": loads_json(row["plan_json"], {}),
            "budget": self._budget_for_api(loads_json(row["budget_json"], {})),
            "result": loads_json(row["result_json"], None),
            "error": loads_json(row["error_json"], None),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _event_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": row["run_id"],
            "seq": row["seq"],
            "event_id": row["event_id"],
            "step_id": row["step_id"],
            "agent_id": row["agent_id"],
            "type": row["type"],
            "payload": loads_json(row["payload_json"], {}),
            "timestamp": row["timestamp"],
        }

    def _append_event_tx(
        self,
        con: sqlite3.Connection,
        run_id: str,
        event_type: str,
        payload: dict[str, Any] | None,
        step_id: str | None = None,
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        seq = int(con.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE run_id=?", (run_id,)).fetchone()[0])
        event_id = f"evt_{uuid4().hex}"
        timestamp = utc_now()
        con.execute(
            """
            INSERT INTO events(run_id,seq,event_id,step_id,agent_id,type,payload_json,timestamp)
            VALUES(?,?,?,?,?,?,?,?)
            """,
            (run_id, seq, event_id, step_id, agent_id, event_type, dumps_json(payload or {}), timestamp),
        )
        row = con.execute("SELECT * FROM events WHERE run_id=? AND seq=?", (run_id, seq)).fetchone()
        return self._event_dict(row)

    def _normalize_request(self, request: dict[str, Any]) -> dict[str, Any]:
        request_key = str(request.get("request_key") or "").strip()
        goal = str(request.get("goal") or "").strip()
        if not request_key:
            raise RuntimeRepositoryError("INVALID_REQUEST", "request_key 不能为空", 422)
        if not goal:
            raise RuntimeRepositoryError("INVALID_REQUEST", "goal 不能为空", 422)
        preset = str(request.get("preset") or "workflow")
        planner_mode = str(request.get("planner_mode") or "demo")
        source_mode = str(request.get("source_mode") or "replay")
        if preset not in {"workflow", "react", "plan_execute", "multi_agent"}:
            raise RuntimeRepositoryError("INVALID_PRESET", "preset 非法", 422)
        if planner_mode not in {"demo", "llm"}:
            raise RuntimeRepositoryError("INVALID_PLANNER_MODE", "planner_mode 非法", 422)
        if source_mode not in {"replay", "live"}:
            raise RuntimeRepositoryError("INVALID_SOURCE_MODE", "source_mode 非法", 422)
        budget_input = request.get("budget") or request.get("budgets") or {}
        if not isinstance(budget_input, dict):
            raise RuntimeRepositoryError("INVALID_BUDGET", "budget 必须是对象", 422)
        budget = dict(DEFAULT_BUDGET)
        budget.update(self._budget_for_storage(sanitize_json(budget_input)))
        plan = sanitize_json(request.get("plan") or {})
        return {
            "request_key": request_key,
            "goal": goal,
            "preset": preset,
            "planner_mode": planner_mode,
            "source_mode": source_mode,
            "scenario_id": request.get("scenario_id"),
            "plan": plan,
            "budget": budget,
        }

    def create_run(self, request: dict[str, Any]) -> dict[str, Any]:
        normalized = self._normalize_request(request)
        request_fp = fingerprint(normalized)
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                existing = con.execute("SELECT * FROM runs WHERE request_key=?", (normalized["request_key"],)).fetchone()
                if existing is not None:
                    if existing["request_fingerprint"] == request_fp:
                        con.commit()
                        return self._row_to_run(existing)
                    raise RuntimeRepositoryError("REQUEST_KEY_CONFLICT", "相同 request_key 的入参不一致", 409)
                now = utc_now()
                run_id = f"run_{uuid4().hex}"
                thread_id = f"thread_{uuid4().hex}"
                con.execute(
                    """
                    INSERT INTO runs(run_id,thread_id,request_key,request_fingerprint,goal,preset,planner_mode,source_mode,
                        scenario_id,status,version,plan_revision,plan_json,budget_json,result_json,error_json,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        run_id,
                        thread_id,
                        normalized["request_key"],
                        request_fp,
                        normalized["goal"],
                        normalized["preset"],
                        normalized["planner_mode"],
                        normalized["source_mode"],
                        normalized["scenario_id"],
                        "queued",
                        1,
                        int(request.get("plan_revision") or 0),
                        dumps_json(normalized["plan"]),
                        dumps_json(normalized["budget"]),
                        None,
                        None,
                        now,
                        now,
                    ),
                )
                self._append_event_tx(con, run_id, "run_created", {"status": "queued", "version": 1})
                row = self._require_run_row(con, run_id)
                con.commit()
                return self._row_to_run(row)
            except Exception:
                con.rollback()
                raise

    def get_run(self, run_id: str) -> dict[str, Any]:
        with closing(self._connect()) as con:
            return self._row_to_run(self._require_run_row(con, run_id))

    def list_runs(self, limit: int = 50, offset: int = 0, status: str | None = None) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        with closing(self._connect()) as con:
            if status is not None:
                if status not in RUN_STATUSES:
                    raise RuntimeRepositoryError("INVALID_RUN_STATUS", "Run status 非法", 422)
                rows = con.execute(
                    "SELECT * FROM runs WHERE status=? ORDER BY updated_at DESC, created_at DESC LIMIT ? OFFSET ?",
                    (status, limit, offset),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM runs ORDER BY updated_at DESC, created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            return [self._row_to_run(row) for row in rows]

    def update_run(self, run_id: str, changes: dict[str, Any], expected_version: int | None = None) -> dict[str, Any]:
        allowed = {"status", "plan_revision", "plan", "budget", "result", "error"}
        unknown = set(changes) - allowed
        if unknown:
            raise RuntimeRepositoryError("INVALID_RUN_CHANGE", f"Run 字段不可更新: {sorted(unknown)}", 422, run_id=run_id)
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                row = self._require_run_row(con, run_id)
                if expected_version is not None and int(expected_version) != int(row["version"]):
                    raise RuntimeRepositoryError("VERSION_CONFLICT", "Run 版本冲突", 409, run_id=run_id)
                current = self._row_to_run(row)
                next_values = dict(current)
                for key, value in changes.items():
                    next_values[key] = sanitize_json(value)
                if "status" in changes and next_values["status"] not in RUN_STATUSES:
                    raise RuntimeRepositoryError("INVALID_RUN_STATUS", "Run status 非法", 422, run_id=run_id)
                changed = any(next_values[key] != current[key] for key in allowed if key in changes)
                status_changed = "status" in changes and next_values["status"] != current["status"]
                if not changed:
                    con.commit()
                    return current
                new_version = int(row["version"]) + 1
                now = utc_now()
                con.execute(
                    """
                    UPDATE runs SET status=?, version=?, plan_revision=?, plan_json=?, budget_json=?, result_json=?, error_json=?, updated_at=?
                    WHERE run_id=?
                    """,
                    (
                        next_values["status"],
                        new_version,
                        int(next_values["plan_revision"]),
                        dumps_json(next_values["plan"]),
                        dumps_json(self._budget_for_storage(next_values["budget"])),
                        dumps_json(next_values["result"]) if next_values["result"] is not None else None,
                        dumps_json(next_values["error"]) if next_values["error"] is not None else None,
                        now,
                        run_id,
                    ),
                )
                if status_changed:
                    self._append_event_tx(
                        con,
                        run_id,
                        "run_status_changed",
                        {"old_status": current["status"], "new_status": next_values["status"], "version": new_version},
                    )
                updated = self._row_to_run(self._require_run_row(con, run_id))
                con.commit()
                return updated
            except Exception:
                con.rollback()
                raise

    def append_event(self, run_id: str, event_type: str, payload: dict[str, Any], step_id: str | None = None, agent_id: str | None = None) -> dict[str, Any]:
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                self._require_run_row(con, run_id)
                event = self._append_event_tx(con, run_id, event_type, payload, step_id, agent_id)
                con.commit()
                return event
            except Exception:
                con.rollback()
                raise

    def list_events(self, run_id: str, after: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        with closing(self._connect()) as con:
            self._require_run_row(con, run_id)
            rows = con.execute(
                "SELECT * FROM events WHERE run_id=? AND seq>? ORDER BY seq ASC LIMIT ?",
                (run_id, int(after), limit),
            ).fetchall()
            return [self._event_dict(row) for row in rows]

    def acquire_lease(self, run_id: str, owner: str, ttl: int = 30) -> bool:
        owner = str(owner).strip()
        if not owner:
            raise RuntimeRepositoryError("INVALID_LEASE_OWNER", "lease owner 不能为空", 422, run_id=run_id)
        expires_at = (datetime.now(timezone.utc) + timedelta(seconds=int(ttl))).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                row = self._require_run_row(con, run_id)
                current_expiry = parse_utc(row["lease_expires_at"])
                now = datetime.now(timezone.utc)
                if row["lease_owner"] and row["lease_owner"] != owner and current_expiry and current_expiry > now:
                    con.commit()
                    return False
                con.execute("UPDATE runs SET lease_owner=?, lease_expires_at=? WHERE run_id=?", (owner, expires_at, run_id))
                con.commit()
                return True
            except Exception:
                con.rollback()
                raise

    def renew_lease(self, run_id: str, owner: str, ttl: int = 30) -> bool:
        expires_at = (datetime.now(timezone.utc) + timedelta(seconds=int(ttl))).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                row = self._require_run_row(con, run_id)
                current_expiry = parse_utc(row["lease_expires_at"])
                if row["lease_owner"] != owner or not current_expiry or current_expiry <= datetime.now(timezone.utc):
                    con.commit()
                    return False
                con.execute("UPDATE runs SET lease_expires_at=? WHERE run_id=?", (expires_at, run_id))
                con.commit()
                return True
            except Exception:
                con.rollback()
                raise

    def release_lease(self, run_id: str, owner: str) -> bool:
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                row = self._require_run_row(con, run_id)
                if row["lease_owner"] != owner:
                    con.commit()
                    return False
                con.execute("UPDATE runs SET lease_owner=NULL, lease_expires_at=NULL WHERE run_id=?", (run_id,))
                con.commit()
                return True
            except Exception:
                con.rollback()
                raise

    def recover_interrupted(self, owner: str | None = None) -> list[dict[str, Any]]:
        recovered: list[dict[str, Any]] = []
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                if owner:
                    rows = con.execute("SELECT * FROM runs WHERE status='running' AND lease_owner=?", (owner,)).fetchall()
                else:
                    rows = con.execute("SELECT * FROM runs WHERE status='running'").fetchall()
                now = datetime.now(timezone.utc)
                for row in rows:
                    expiry = parse_utc(row["lease_expires_at"])
                    if owner is None and expiry and expiry > now:
                        continue
                    new_version = int(row["version"]) + 1
                    con.execute(
                        "UPDATE runs SET status='interrupted', version=?, updated_at=?, lease_owner=NULL, lease_expires_at=NULL WHERE run_id=?",
                        (new_version, utc_now(), row["run_id"]),
                    )
                    self._append_event_tx(
                        con,
                        row["run_id"],
                        "run_status_changed",
                        {"old_status": "running", "new_status": "interrupted", "version": new_version, "reason": "recovered_after_restart"},
                    )
                    recovered.append(self._row_to_run(self._require_run_row(con, row["run_id"])))
                con.commit()
                return recovered
            except Exception:
                con.rollback()
                raise

    def put_evidence(self, run_id: str, evidence: dict[str, Any]) -> dict[str, Any]:
        allowed_sources = {"local", "web", "browser", "calculation"}
        source_type = str(evidence.get("source_type") or "")
        if source_type not in allowed_sources:
            raise RuntimeRepositoryError("INVALID_EVIDENCE_SOURCE", "Evidence source_type 非法", 422, run_id=run_id)
        locator = str(evidence.get("locator") or "")
        quote = str(evidence.get("quote") or "")
        content_hash = str(evidence.get("content_hash") or fingerprint({"locator": locator, "quote": quote}))
        evidence_id = str(evidence.get("evidence_id") or f"ev_{fingerprint({'run_id': run_id, 'source_type': source_type, 'locator': locator, 'quote': quote})[:32]}")
        retrieved_at = str(evidence.get("retrieved_at") or utc_now())
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                self._require_run_row(con, run_id)
                existing = con.execute("SELECT * FROM evidence WHERE evidence_id=?", (evidence_id,)).fetchone()
                if existing is not None:
                    con.commit()
                    return self._evidence_dict(existing)
                con.execute(
                    """
                    INSERT INTO evidence(evidence_id,run_id,source_type,locator,quote,content_hash,retrieved_at,snapshot_id,metadata_json,created_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        evidence_id,
                        run_id,
                        source_type,
                        locator,
                        quote,
                        content_hash,
                        retrieved_at,
                        evidence.get("snapshot_id"),
                        dumps_json(evidence.get("metadata") or {}),
                        utc_now(),
                    ),
                )
                self._append_event_tx(con, run_id, "evidence_added", {"evidence_id": evidence_id, "source_type": source_type})
                row = con.execute("SELECT * FROM evidence WHERE evidence_id=?", (evidence_id,)).fetchone()
                con.commit()
                return self._evidence_dict(row)
            except Exception:
                con.rollback()
                raise

    def _evidence_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "evidence_id": row["evidence_id"],
            "source_type": row["source_type"],
            "locator": row["locator"],
            "quote": row["quote"],
            "content_hash": row["content_hash"],
            "retrieved_at": row["retrieved_at"],
            "snapshot_id": row["snapshot_id"],
            "metadata": loads_json(row["metadata_json"], {}),
        }

    def list_evidence(self, run_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as con:
            self._require_run_row(con, run_id)
            rows = con.execute("SELECT * FROM evidence WHERE run_id=? ORDER BY created_at, evidence_id", (run_id,)).fetchall()
            return [self._evidence_dict(row) for row in rows]

    def begin_tool_call(self, call_key: str, run_id: str, step_id: str | None, tool_name: str, arguments: dict[str, Any], effect_type: str) -> dict[str, Any]:
        safe_arguments = sanitize_json(arguments or {})
        arguments_hash = fingerprint(safe_arguments)
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                self._require_run_row(con, run_id)
                existing = con.execute("SELECT * FROM tool_calls WHERE call_key=?", (call_key,)).fetchone()
                if existing is not None:
                    if existing["run_id"] != run_id or existing["arguments_hash"] != arguments_hash or existing["tool_name"] != tool_name:
                        raise RuntimeRepositoryError("TOOL_CALL_CONFLICT", "call_key 已用于不同工具调用", 409, run_id=run_id)
                    con.commit()
                    return self._tool_call_dict(existing)
                now = utc_now()
                con.execute(
                    """
                    INSERT INTO tool_calls(call_key,run_id,step_id,tool_name,arguments_json,arguments_hash,effect_type,status,result_json,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (call_key, run_id, step_id, tool_name, dumps_json(safe_arguments), arguments_hash, effect_type, "pending", None, now, now),
                )
                self._append_event_tx(con, run_id, "tool_started", {"call_key": call_key, "tool_name": tool_name}, step_id=step_id)
                row = con.execute("SELECT * FROM tool_calls WHERE call_key=?", (call_key,)).fetchone()
                con.commit()
                return self._tool_call_dict(row)
            except Exception:
                con.rollback()
                raise

    def finish_tool_call(self, call_key: str, result: dict[str, Any]) -> dict[str, Any]:
        safe_result = sanitize_json(result or {})
        status = str(safe_result.get("status") or "succeeded")
        if status not in {"succeeded", "failed", "blocked", "unknown_effect"}:
            raise RuntimeRepositoryError("INVALID_TOOL_STATUS", "Tool result status 非法", 422)
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                row = con.execute("SELECT * FROM tool_calls WHERE call_key=?", (call_key,)).fetchone()
                if row is None:
                    raise RuntimeRepositoryError("TOOL_CALL_NOT_FOUND", "ToolCall 不存在", 404)
                if row["status"] in {"succeeded", "failed", "blocked", "unknown_effect"}:
                    con.commit()
                    return self._tool_call_dict(row)
                now = utc_now()
                con.execute(
                    "UPDATE tool_calls SET status=?, result_json=?, updated_at=? WHERE call_key=?",
                    (status, dumps_json(safe_result), now, call_key),
                )
                self._append_event_tx(con, row["run_id"], "tool_finished", {"call_key": call_key, "status": status}, step_id=row["step_id"])
                updated = con.execute("SELECT * FROM tool_calls WHERE call_key=?", (call_key,)).fetchone()
                con.commit()
                return self._tool_call_dict(updated)
            except Exception:
                con.rollback()
                raise

    def resolve_tool_call(self, call_key: str, status: str, result: dict[str, Any]) -> dict[str, Any]:
        if status not in {"succeeded", "failed", "blocked"}:
            raise RuntimeRepositoryError("INVALID_TOOL_STATUS", "Tool reconcile status 非法", 422)
        safe_result = sanitize_json(result or {})
        safe_result["status"] = status
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                row = con.execute("SELECT * FROM tool_calls WHERE call_key=?", (call_key,)).fetchone()
                if row is None:
                    raise RuntimeRepositoryError("TOOL_CALL_NOT_FOUND", "ToolCall 不存在", 404)
                if row["status"] != "unknown_effect":
                    raise RuntimeRepositoryError("TOOL_CALL_NOT_UNKNOWN", "只有 unknown_effect 调用可 reconcile", 409, run_id=row["run_id"])
                con.execute(
                    "UPDATE tool_calls SET status=?, result_json=?, updated_at=? WHERE call_key=?",
                    (status, dumps_json(safe_result), utc_now(), call_key),
                )
                self._append_event_tx(con, row["run_id"], "tool_reconciled", {"call_key": call_key, "status": status}, step_id=row["step_id"])
                updated = con.execute("SELECT * FROM tool_calls WHERE call_key=?", (call_key,)).fetchone()
                con.commit()
                return self._tool_call_dict(updated)
            except Exception:
                con.rollback()
                raise

    def _tool_call_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "call_key": row["call_key"],
            "run_id": row["run_id"],
            "step_id": row["step_id"],
            "tool_name": row["tool_name"],
            "arguments": loads_json(row["arguments_json"], {}),
            "arguments_hash": row["arguments_hash"],
            "effect_type": row["effect_type"],
            "status": row["status"],
            "result": loads_json(row["result_json"], None),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_tool_call(self, call_key: str) -> dict[str, Any]:
        with closing(self._connect()) as con:
            row = con.execute("SELECT * FROM tool_calls WHERE call_key=?", (call_key,)).fetchone()
            if row is None:
                raise RuntimeRepositoryError("TOOL_CALL_NOT_FOUND", "ToolCall 不存在", 404)
            return self._tool_call_dict(row)

    def list_tool_calls(self, run_id: str | None = None) -> list[dict[str, Any]]:
        with closing(self._connect()) as con:
            if run_id is not None:
                self._require_run_row(con, run_id)
                rows = con.execute("SELECT * FROM tool_calls WHERE run_id=? ORDER BY created_at", (run_id,)).fetchall()
            else:
                rows = con.execute("SELECT * FROM tool_calls ORDER BY created_at").fetchall()
            return [self._tool_call_dict(row) for row in rows]

    def create_approval(
        self,
        run_id: str,
        step_id: str | None,
        tool_name: str,
        arguments: dict[str, Any],
        plan_revision: int,
        input_hash: str,
        expires_at: str,
    ) -> dict[str, Any]:
        safe_arguments = sanitize_json(arguments or {})
        approval_key = fingerprint(
            {"run_id": run_id, "step_id": step_id, "tool_name": tool_name, "arguments": safe_arguments, "plan_revision": plan_revision, "input_hash": input_hash}
        )
        approval_id = "ap_" + approval_key[:32]
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                self._require_run_row(con, run_id)
                existing = con.execute("SELECT * FROM approvals WHERE approval_key=?", (approval_key,)).fetchone()
                if existing is not None:
                    if parse_utc(existing["expires_at"]) > datetime.now(timezone.utc) and existing["status"] != "expired":
                        con.commit()
                        return self._approval_dict(existing)
                    con.execute("UPDATE approvals SET approval_key=?, status='expired', version=version+1, updated_at=? WHERE approval_id=?",
                                (approval_key + ":" + existing["approval_id"], utc_now(), existing["approval_id"]))
                    self._append_event_tx(con, run_id, "approval_expired",
                                          {"approval_id": existing["approval_id"]}, step_id=step_id)
                    approval_id = "ap_" + uuid4().hex
                now = utc_now()
                con.execute(
                    """
                    INSERT INTO approvals(approval_id,approval_key,run_id,step_id,tool_name,arguments_json,plan_revision,input_hash,status,decision,edited_input_json,note,expires_at,version,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (approval_id, approval_key, run_id, step_id, tool_name, dumps_json(safe_arguments), int(plan_revision), input_hash, "pending", None, None, None, expires_at, 1, now, now),
                )
                self._append_event_tx(con, run_id, "approval_requested", {"approval_id": approval_id, "tool_name": tool_name}, step_id=step_id)
                row = con.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
                con.commit()
                return self._approval_dict(row)
            except Exception:
                con.rollback()
                raise

    def _approval_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "approval_id": row["approval_id"],
            "run_id": row["run_id"],
            "step_id": row["step_id"],
            "tool_name": row["tool_name"],
            "arguments": loads_json(row["arguments_json"], {}),
            "plan_revision": row["plan_revision"],
            "input_hash": row["input_hash"],
            "status": row["status"],
            "decision": row["decision"],
            "edited_input": loads_json(row["edited_input_json"], None),
            "note": row["note"],
            "expires_at": row["expires_at"],
            "version": row["version"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_approval(self, approval_id: str) -> dict[str, Any]:
        with closing(self._connect()) as con:
            row = con.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
            if row is None:
                raise RuntimeRepositoryError("APPROVAL_NOT_FOUND", "Approval 不存在", 404)
            return self._approval_dict(row)

    def list_approvals(self, run_id: str | None = None) -> list[dict[str, Any]]:
        with closing(self._connect()) as con:
            if run_id is not None:
                self._require_run_row(con, run_id)
                rows = con.execute("SELECT * FROM approvals WHERE run_id=? ORDER BY created_at", (run_id,)).fetchall()
            else:
                rows = con.execute("SELECT * FROM approvals ORDER BY created_at").fetchall()
            return [self._approval_dict(row) for row in rows]

    def decide_approval(
        self,
        approval_id: str | None = None,
        decision: str | None = None,
        expected_version: int | None = None,
        edited_input: dict[str, Any] | None = None,
        note: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if approval_id is None:
            approval_id = kwargs.get("id")
        if approval_id is None:
            raise RuntimeRepositoryError("INVALID_APPROVAL_ID", "Approval ID 不能为空", 422)
        if decision not in {"approve", "reject", "edit"}:
            raise RuntimeRepositoryError("INVALID_APPROVAL_DECISION", "Approval decision 非法", 422)
        if expected_version is None:
            raise RuntimeRepositoryError("APPROVAL_VERSION_REQUIRED", "expected_version 不能为空", 422)
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                row = con.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
                if row is None:
                    raise RuntimeRepositoryError("APPROVAL_NOT_FOUND", "Approval 不存在", 404)
                current = self._approval_dict(row)
                if current["decision"] is not None:
                    if current["decision"] == decision:
                        con.commit()
                        return current
                    raise RuntimeRepositoryError("APPROVAL_ALREADY_DECIDED", "Approval 已完成不同决策", 409, run_id=current["run_id"])
                if current["status"] == "expired":
                    raise RuntimeRepositoryError("APPROVAL_EXPIRED", "Approval 已过期", 409, run_id=current["run_id"])
                if int(expected_version) != int(row["version"]):
                    raise RuntimeRepositoryError("APPROVAL_VERSION_CONFLICT", "Approval 版本冲突", 409, run_id=current["run_id"])
                run_row = self._require_run_row(con, current["run_id"])
                if int(run_row["plan_revision"]) != int(row["plan_revision"]):
                    raise RuntimeRepositoryError("APPROVAL_PLAN_CHANGED", "计划版本已变化，旧审批失效", 409, run_id=current["run_id"])
                expiry = parse_utc(row["expires_at"])
                if expiry and expiry.tzinfo is None:
                    expiry = expiry.replace(tzinfo=timezone.utc)
                if expiry and expiry <= datetime.now(timezone.utc):
                    new_version = int(row["version"]) + 1
                    con.execute(
                        "UPDATE approvals SET status='expired', version=?, updated_at=? WHERE approval_id=?",
                        (new_version, utc_now(), approval_id),
                    )
                    self._append_event_tx(con, current["run_id"], "approval_expired", {"approval_id": approval_id}, step_id=current["step_id"])
                    con.commit()
                    raise RuntimeRepositoryError("APPROVAL_EXPIRED", "Approval 已过期", 409, run_id=current["run_id"])
                status = {"approve": "approved", "reject": "rejected", "edit": "edited"}[decision]
                new_version = int(row["version"]) + 1
                con.execute(
                    """
                    UPDATE approvals SET status=?, decision=?, edited_input_json=?, note=?, version=?, updated_at=?
                    WHERE approval_id=?
                    """,
                    (
                        status,
                        decision,
                        dumps_json(edited_input) if edited_input is not None else None,
                        note,
                        new_version,
                        utc_now(),
                        approval_id,
                    ),
                )
                self._append_event_tx(
                    con,
                    current["run_id"],
                    "approval_decided",
                    {"approval_id": approval_id, "decision": decision, "version": new_version},
                    step_id=current["step_id"],
                )
                updated = con.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
                con.commit()
                return self._approval_dict(updated)
            except Exception:
                con.rollback()
                raise

    def record_checkpoint(self, run_id: str, namespace: str, checkpoint_id: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                self._require_run_row(con, run_id)
                created_at = utc_now()
                row_id = "ckpt_" + fingerprint({"run_id": run_id, "namespace": namespace, "checkpoint_id": checkpoint_id})[:32]
                con.execute(
                    """
                    INSERT OR IGNORE INTO checkpoint_refs(id,run_id,namespace,checkpoint_id,created_at,metadata_json)
                    VALUES(?,?,?,?,?,?)
                    """,
                    (row_id, run_id, namespace, checkpoint_id, created_at, dumps_json(metadata or {})),
                )
                row = con.execute("SELECT * FROM checkpoint_refs WHERE id=?", (row_id,)).fetchone()
                con.commit()
                return self._checkpoint_dict(row)
            except Exception:
                con.rollback()
                raise

    def list_checkpoints(self, run_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as con:
            self._require_run_row(con, run_id)
            rows = con.execute("SELECT * FROM checkpoint_refs WHERE run_id=? ORDER BY created_at, id", (run_id,)).fetchall()
            return [self._checkpoint_dict(row) for row in rows]

    def _checkpoint_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "run_id": row["run_id"],
            "namespace": row["namespace"],
            "checkpoint_id": row["checkpoint_id"],
            "created_at": row["created_at"],
            "metadata": loads_json(row["metadata_json"], {}),
        }

    def upsert_browser_session(self, run_id: str, session: dict[str, Any]) -> dict[str, Any]:
        session_id = str(session.get("session_id") or "")
        if not session_id:
            raise RuntimeRepositoryError("INVALID_BROWSER_SESSION", "session_id 不能为空", 422, run_id=run_id)
        control_state = str(session.get("control_state") or session.get("state") or "agent_control")
        with closing(self._connect()) as con:
            self._begin(con)
            try:
                self._require_run_row(con, run_id)
                updated_at = utc_now()
                con.execute(
                    """
                    INSERT INTO browser_sessions(session_id,run_id,control_state,observation_id,url,metadata_json,updated_at)
                    VALUES(?,?,?,?,?,?,?)
                    ON CONFLICT(session_id) DO UPDATE SET control_state=excluded.control_state,
                        observation_id=excluded.observation_id,url=excluded.url,metadata_json=excluded.metadata_json,updated_at=excluded.updated_at
                    """,
                    (
                        session_id,
                        run_id,
                        control_state,
                        session.get("observation_id"),
                        session.get("url"),
                        dumps_json(session.get("metadata") or session),
                        updated_at,
                    ),
                )
                row = con.execute("SELECT * FROM browser_sessions WHERE session_id=?", (session_id,)).fetchone()
                con.commit()
                return self._browser_session_dict(row)
            except Exception:
                con.rollback()
                raise

    def list_browser_sessions(self, run_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as con:
            self._require_run_row(con, run_id)
            rows = con.execute("SELECT * FROM browser_sessions WHERE run_id=? ORDER BY updated_at, session_id", (run_id,)).fetchall()
            return [self._browser_session_dict(row) for row in rows]

    def _browser_session_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        metadata = loads_json(row["metadata_json"], {})
        return {
            "session_id": row["session_id"],
            "run_id": row["run_id"],
            "control_state": row["control_state"],
            "observation_id": row["observation_id"],
            "url": row["url"],
            "metadata": metadata,
            "updated_at": row["updated_at"],
        }


RuntimeRepository = Repository
