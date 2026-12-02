"""KnowSource 运行时通用模型与安全 JSON 工具。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any

from .config import SECRET_FIELD_NAMES, SECRET_FIELD_SUFFIXES


class RuntimeStoreError(RuntimeError):
    """带 API 错误码与 HTTP 状态码的运行时错误。"""

    def __init__(self, code: str, message: str, status_code: int = 500, retryable: bool = False, run_id: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.run_id = run_id

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.run_id:
            data["run_id"] = self.run_id
        return data


class RuntimeRepositoryError(RuntimeStoreError):
    """SQLite 运行时仓库错误。"""


class RuntimeArtifactError(RuntimeStoreError):
    """ArtifactStore 受控读写错误。"""


@dataclass(frozen=True)
class JsonBlob:
    """标记已经过安全序列化的 JSON 文本。"""

    text: str


def utc_now() -> str:
    """返回秒级 UTC ISO 时间，便于 SQLite 字符串排序。"""

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value)


def _is_secret_key(key: str) -> bool:
    """只屏蔽精确敏感字段，不屏蔽 request_key/call_key/submission_key/tokens 等业务值。"""

    lowered = key.lower().replace("-", "_")
    if lowered in SECRET_FIELD_NAMES:
        return True
    return any(lowered.endswith(suffix) for suffix in SECRET_FIELD_SUFFIXES)


def sanitize_json(value: Any) -> Any:
    """递归生成不含明显密钥字段且可 JSON 序列化的对象。"""

    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            skey = str(key)
            clean[skey] = "[REDACTED]" if _is_secret_key(skey) else sanitize_json(item)
        return clean
    if isinstance(value, (list, tuple, set)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, bytes):
        return {"bytes_sha256": sha256(value).hexdigest(), "size": len(value)}
    return str(value)


def dumps_json(value: Any) -> str:
    return json.dumps(sanitize_json(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def loads_json(text: str | None, default: Any = None) -> Any:
    if text is None or text == "":
        return default
    return json.loads(text)


def fingerprint(value: Any) -> str:
    return sha256(dumps_json(value).encode("utf-8")).hexdigest()
