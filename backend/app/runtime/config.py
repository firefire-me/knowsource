"""KnowSource 运行时基础配置。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


RUN_STATUSES = {
    "queued",
    "running",
    "paused",
    "waiting_input",
    "interrupted",
    "cancelling",
    "completed",
    "failed",
    "cancelled",
}

TERMINAL_RUN_STATUSES = {"completed", "failed", "cancelled"}

DEFAULT_BUDGET: dict[str, int] = {
    "max_model_steps": 16,
    "max_tool_calls": 24,
    "max_search_rounds": 3,
    "max_tokens": 24000,
    "max_active_seconds": 180,
    "model_steps": 0,
    "tool_calls": 0,
    "search_rounds": 0,
    "tokens": 0,
    "active_seconds": 0,
}

SECRET_FIELD_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "x_api_key",
        "access_token",
        "token",
        "accesstoken",
        "refresh_token",
        "refreshtoken",
        "authorization",
        "cookie",
        "password",
        "passwd",
        "client_secret",
        "secret",
        "private_key",
        "privatekey",
        "session_cookie",
    }
)

SECRET_FIELD_SUFFIXES = ("_api_key", "_access_token", "_refresh_token", "_secret", "_password", "_cookie")


@dataclass(frozen=True)
class RuntimeConfig:
    """SQLite 运行时仓库配置。"""

    root_dir: Path
    database_name: str = "app.db"
    busy_timeout_ms: int = 5000
    lease_ttl_seconds: int = 30


@dataclass(frozen=True)
class ArtifactConfig:
    """本地 Artifact 受控存储配置。"""

    root_dir: Path
    max_bytes: int = 1024 * 1024
    allowed_kinds: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {"text", "json", "csv", "code", "image", "binary", "result", "snapshot"}
        )
    )
