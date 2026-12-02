"""受控 Artifact 本地内容寻址存储。"""
from __future__ import annotations

import os
import re
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from .config import ArtifactConfig
from .models import RuntimeArtifactError, dumps_json, loads_json, sanitize_json, utc_now

_ARTIFACT_ID_RE = re.compile(r"^art_[0-9a-f]{32}$")
_SAFE_KIND_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,64}$")


class ArtifactStore:
    """只允许在根目录内按内容指纹写入和读取 Artifact。"""

    def __init__(self, root_dir: str | Path, max_bytes: int = 1024 * 1024):
        self.config = ArtifactConfig(root_dir=Path(root_dir), max_bytes=max_bytes)
        self.root = self.config.root_dir.resolve()
        self._prepare_root()

    def _prepare_root(self) -> None:
        if self.config.root_dir.exists() and self.config.root_dir.is_symlink():
            raise RuntimeArtifactError("ARTIFACT_ROOT_SYMLINK", "Artifact 根目录不能是符号链接", 422)
        self.config.root_dir.mkdir(parents=True, exist_ok=True)
        self.root = self.config.root_dir.resolve()
        (self.root / "content").mkdir(exist_ok=True)
        (self.root / "metadata").mkdir(exist_ok=True)
        self._assert_safe_path(self.root / "content")
        self._assert_safe_path(self.root / "metadata")

    def _assert_safe_path(self, path: Path) -> Path:
        candidate = Path(os.path.abspath(path))
        try:
            original_relative = candidate.relative_to(self.root)
        except ValueError as exc:
            raise RuntimeArtifactError("ARTIFACT_PATH_ESCAPE", "Artifact 路径越界", 422) from exc
        current = self.root
        for part in original_relative.parts:
            current = current / part
            if current.exists() and current.is_symlink():
                raise RuntimeArtifactError("ARTIFACT_SYMLINK", "Artifact 路径包含符号链接", 422)
        resolved = path.resolve(strict=False)
        if os.path.commonpath([str(self.root), str(resolved)]) != str(self.root):
            raise RuntimeArtifactError("ARTIFACT_PATH_ESCAPE", "Artifact 路径越界", 422)
        return resolved

    def _validate_filename(self, filename: str | None) -> str | None:
        if filename is None:
            return None
        if "\x00" in filename:
            raise RuntimeArtifactError("INVALID_ARTIFACT_FILENAME", "Artifact 文件名非法", 422)
        path = PurePosixPath(filename)
        if path.is_absolute() or len(path.parts) != 1 or path.name in {"", ".", ".."} or path.name != filename:
            raise RuntimeArtifactError("INVALID_ARTIFACT_FILENAME", "Artifact 文件名必须是不含路径的 basename", 422)
        return filename

    def _validate_kind(self, kind: str) -> str:
        if not kind or not _SAFE_KIND_RE.match(kind):
            raise RuntimeArtifactError("INVALID_ARTIFACT_KIND", "Artifact kind 非法", 422)
        return kind

    def _metadata_path(self, artifact_id: str) -> Path:
        if not _ARTIFACT_ID_RE.match(artifact_id):
            raise RuntimeArtifactError("INVALID_ARTIFACT_ID", "Artifact ID 非法", 422)
        return self._assert_safe_path(self.root / "metadata" / f"{artifact_id}.json")

    def _content_path(self, content_hash: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", content_hash):
            raise RuntimeArtifactError("INVALID_CONTENT_HASH", "Artifact 内容指纹非法", 422)
        directory = self._assert_safe_path(self.root / "content" / content_hash[:2])
        directory.mkdir(exist_ok=True)
        return self._assert_safe_path(directory / f"{content_hash}.bin")

    def put_bytes(self, data: bytes, kind: str, filename: str | None = None, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        if not isinstance(data, (bytes, bytearray)):
            raise RuntimeArtifactError("INVALID_ARTIFACT_DATA", "Artifact data 必须是 bytes", 422)
        raw = bytes(data)
        if len(raw) > self.config.max_bytes:
            raise RuntimeArtifactError("ARTIFACT_TOO_LARGE", "Artifact 超过大小限制", 413)
        kind = self._validate_kind(kind)
        filename = self._validate_filename(filename)
        content_hash = sha256(raw).hexdigest()
        artifact_id = "art_" + sha256(f"{kind}\0{filename or ''}\0{content_hash}".encode("utf-8")).hexdigest()[:32]
        content_path = self._content_path(content_hash)
        relative_path = content_path.relative_to(self.root).as_posix()

        if content_path.exists():
            if content_path.is_symlink() or content_path.stat().st_size > self.config.max_bytes:
                raise RuntimeArtifactError("ARTIFACT_UNSAFE_EXISTING", "已有 Artifact 内容不安全", 422)
            if sha256(content_path.read_bytes()).hexdigest() != content_hash:
                raise RuntimeArtifactError("ARTIFACT_HASH_MISMATCH", "已有 Artifact 内容指纹不匹配", 409)
        else:
            tmp_path = self._assert_safe_path(content_path.with_name(f".{content_path.name}.{uuid4().hex}.tmp"))
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(tmp_path, flags, 0o600)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_path, content_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

        record = {
            "artifact_id": artifact_id,
            "relative_path": relative_path,
            "content_hash": content_hash,
            "size": len(raw),
            "kind": kind,
            "filename": filename,
            "metadata": sanitize_json(metadata or {}),
            "created_at": utc_now(),
        }
        meta_path = self._metadata_path(artifact_id)
        if meta_path.exists():
            if meta_path.is_symlink():
                raise RuntimeArtifactError("ARTIFACT_SYMLINK", "Artifact metadata 是符号链接", 422)
            existing = loads_json(meta_path.read_text(encoding="utf-8"), {})
            if existing.get("content_hash") == content_hash and existing.get("relative_path") == relative_path:
                return existing
            raise RuntimeArtifactError("ARTIFACT_ID_CONFLICT", "Artifact ID 冲突", 409)
        tmp_meta = self._assert_safe_path(meta_path.with_name(f".{meta_path.name}.{uuid4().hex}.tmp"))
        tmp_meta.write_text(dumps_json(record), encoding="utf-8")
        os.replace(tmp_meta, meta_path)
        return record

    def get(self, artifact_id: str) -> dict[str, Any]:
        meta_path = self._metadata_path(artifact_id)
        if not meta_path.exists() or meta_path.is_symlink():
            raise RuntimeArtifactError("ARTIFACT_NOT_FOUND", "Artifact 不存在", 404)
        record = loads_json(meta_path.read_text(encoding="utf-8"), {})
        relative_path = record.get("relative_path")
        if not isinstance(relative_path, str):
            raise RuntimeArtifactError("ARTIFACT_METADATA_INVALID", "Artifact metadata 非法", 500)
        self._path_from_relative(relative_path)
        return record

    def _path_from_relative(self, relative_path: str) -> Path:
        rel = PurePosixPath(relative_path)
        if rel.is_absolute() or any(part in {"", ".", ".."} for part in rel.parts):
            raise RuntimeArtifactError("ARTIFACT_PATH_ESCAPE", "Artifact 相对路径非法", 422)
        return self._assert_safe_path(self.root.joinpath(*rel.parts))

    def read_bytes(self, artifact_id: str) -> bytes:
        record = self.get(artifact_id)
        path = self._path_from_relative(record["relative_path"])
        if not path.exists() or path.is_symlink() or not path.is_file():
            raise RuntimeArtifactError("ARTIFACT_NOT_FOUND", "Artifact 内容不存在", 404)
        size = path.stat().st_size
        if size > self.config.max_bytes or size != record.get("size"):
            raise RuntimeArtifactError("ARTIFACT_SIZE_MISMATCH", "Artifact 大小不匹配", 409)
        data = path.read_bytes()
        if sha256(data).hexdigest() != record.get("content_hash"):
            raise RuntimeArtifactError("ARTIFACT_HASH_MISMATCH", "Artifact 内容指纹不匹配", 409)
        return data
