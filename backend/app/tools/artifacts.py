"""Controlled local artifact storage for tools and tests."""
from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


def _safe_filename(filename: str | None, default: str) -> str:
    raw = (filename or default).replace("\\", "/").split("/")[-1].strip()
    allowed = []
    for ch in raw:
        allowed.append(ch if ch.isalnum() or ch in ("-", "_", ".") else "_")
    cleaned = "".join(allowed).strip("._")
    return cleaned or default


class FileArtifactStore:
    """Small filesystem artifact store with content hashes and path control."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        self.root_dir = Path(root_dir or Path(tempfile.gettempdir()) / "knowsource-artifacts")
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.root_dir / "manifest.json"
        self._lock = threading.RLock()
        self._manifest: dict[str, dict[str, Any]] = self._load_manifest()

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if not self._manifest_path.exists():
            return {}
        try:
            data = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    def _save_manifest(self) -> None:
        tmp = self._manifest_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self._manifest, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tmp.replace(self._manifest_path)

    def put_bytes(
        self,
        data: bytes,
        kind: str,
        filename: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        digest = hashlib.sha256(data).hexdigest()
        safe_name = _safe_filename(filename, f"{kind}.bin")
        artifact_id = f"art_{digest[:16]}"
        relative_path = f"{artifact_id}_{safe_name}"
        path = (self.root_dir / relative_path).resolve()
        root = self.root_dir.resolve()
        if root not in path.parents and path != root:
            raise ValueError("artifact path escaped store root")
        with self._lock:
            path.write_bytes(data)
            record = {
                "artifact_id": artifact_id,
                "relative_path": relative_path,
                "content_hash": f"sha256:{digest}",
                "size": len(data),
                "kind": kind,
                "filename": safe_name,
                "metadata": metadata or {},
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self._manifest[artifact_id] = record
            self._save_manifest()
            return dict(record)

    def get(self, artifact_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._manifest.get(artifact_id)
            if record is None:
                raise KeyError(artifact_id)
            return dict(record)

    def read_bytes(self, artifact_id: str) -> bytes:
        record = self.get(artifact_id)
        path = (self.root_dir / record["relative_path"]).resolve()
        root = self.root_dir.resolve()
        if root not in path.parents and path != root:
            raise ValueError("artifact path escaped store root")
        return path.read_bytes()


def get_artifact_store(context: dict[str, Any], config: dict[str, Any]) -> Any:
    store = context.get("artifact_store") or config.get("artifact_store")
    if store is not None:
        return store
    root = config.get("artifact_root")
    store = FileArtifactStore(root)
    config["artifact_store"] = store
    return store
