"""Expense demo APIRouter with JSON persistence and idempotent submission."""
from __future__ import annotations

import json
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class ExpenseConfig:
    data_path: Path


class ExpenseSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: str = Field(min_length=1, max_length=120)
    city: str = Field(min_length=1, max_length=80)
    amount_fen: int = Field(ge=0, le=100_000_000)
    reason: str = Field(min_length=1, max_length=500)
    submission_key: str = Field(min_length=1, max_length=160)


class ExpenseStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._load()["items"])

    def lookup(self, submission_key: str) -> dict[str, Any] | None:
        with self._lock:
            return next((dict(item) for item in self._load()["items"]
                         if item["submission_key"] == submission_key), None)

    def create(self, submission: ExpenseSubmission) -> dict[str, Any]:
        incoming = submission.model_dump()
        with self._lock:
            data = self._load()
            for item in data["items"]:
                if item["submission_key"] == submission.submission_key:
                    comparable = {key: item[key] for key in incoming}
                    if comparable == incoming:
                        return dict(item)
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "code": "SUBMISSION_KEY_CONFLICT",
                            "message": "submission_key already exists with different arguments.",
                            "existing_expense_id": item["expense_id"],
                        },
                    )
            record = {
                "expense_id": f"EXP-{data['next_number']:06d}",
                **incoming,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            data["next_number"] += 1
            data["items"].append(record)
            self._save(data)
            return dict(record)

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"next_number": 1, "items": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise HTTPException(503, "申请记录无法读取，请先核对持久化文件") from exc
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise HTTPException(503, "申请记录结构异常，请先核对持久化文件")
        data.setdefault("next_number", 1)
        data.setdefault("items", [])
        return data

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)


def create_expense_router(config: ExpenseConfig | dict[str, Any] | None = None,
                          store: ExpenseStore | None = None) -> APIRouter:
    if config is None:
        config = ExpenseConfig(Path(tempfile.gettempdir()) / "knowsource-demo-expenses.json")
    elif isinstance(config, dict):
        config = ExpenseConfig(Path(config["data_path"]))
    store = store or ExpenseStore(config.data_path)
    router = APIRouter()

    @router.get("/api/demo/expenses")
    def list_expenses() -> dict[str, Any]:
        return {"items": store.list()}

    @router.post("/api/demo/expenses", status_code=201)
    def create_expense(req: ExpenseSubmission) -> dict[str, Any]:
        return store.create(req)

    @router.get("/api/demo/expenses/by-submission-key/{submission_key}")
    def lookup_expense(submission_key: str) -> dict[str, Any]:
        record = store.lookup(submission_key)
        if record is None:
            raise HTTPException(404, "未找到此识别码的申请")
        return record

    return router


router = create_expense_router()
