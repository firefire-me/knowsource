"""Docker-isolated Python execution tool.

This module never falls back to host execution.  If Docker or the configured
image is unavailable, callers receive a structured DEPENDENCY_UNAVAILABLE
error instead of a fake run.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib
import json
import os
import platform
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .artifacts import get_artifact_store
from .protocol import ToolResult, ToolSpec


class PythonExecuteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=80_000)
    input_artifact_ids: list[str] = Field(default_factory=list)


class PythonDockerTool:
    name = "python_execute"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._containers: dict[str, Any] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            input_schema=PythonExecuteArgs.model_json_schema(),
            output_schema={
                "type": "object",
                "properties": {
                    "stdout": {"type": "string"},
                    "stderr": {"type": "string"},
                    "exit_code": {"type": ["integer", "null"]},
                    "timed_out": {"type": "boolean"},
                    "container_runtime": {"const": "docker"},
                },
                "required": ["stdout", "stderr", "exit_code", "timed_out", "container_runtime"],
            },
            capability="Run approved Python code in a Docker container without network or host workspace access.",
            effect_type="requires_approval",
            timeout=float(self.config.get("python_timeout", 15.0)) + 5.0,
        )

    async def execute(self, args: dict[str, Any], context: dict[str, Any]) -> ToolResult:
        if not context.get("approved", False):
            return ToolResult.blocked(
                "APPROVAL_REQUIRED",
                "python_execute requires approved=True in tool context before code execution.",
                retryable=True,
            )
        try:
            parsed = PythonExecuteArgs.model_validate(args)
        except Exception as exc:
            return ToolResult.failed("VALIDATION_ERROR", str(exc), retryable=False)

        artifact_store = get_artifact_store(context, self.config)
        event_cb = context.get("event_callback")
        call_key = str(context.get("call_key") or f"python_{int(time.time() * 1000)}")
        try:
            approval_fingerprint = self.approval_fingerprint(parsed.model_dump(), artifact_store)
        except Exception as exc:
            return ToolResult.failed("APPROVAL_FINGERPRINT_FAILED", str(exc), retryable=False)
        expected_hash = context.get("approval_input_hash")
        actual_hash = _canonical_hash(approval_fingerprint)
        if expected_hash and expected_hash != actual_hash:
            return ToolResult.blocked(
                "APPROVAL_INPUT_MISMATCH",
                "python_execute approval_input_hash does not match code, inputs, or image fingerprint.",
                retryable=False,
                details={"actual_hash": actual_hash},
            )
        if not approval_fingerprint.get("image_fingerprint", {}).get("available"):
            return ToolResult.failed(
                "DEPENDENCY_UNAVAILABLE",
                "Approved Docker image is unavailable; host execution is forbidden.",
                retryable=False,
                details={"image_fingerprint": approval_fingerprint.get("image_fingerprint", {})},
            )
        run_spec = self._prepare_run(parsed, artifact_store)
        if isinstance(run_spec, ToolResult):
            return run_spec
        run_spec["approval_fingerprint"] = approval_fingerprint
        run_spec["approval_input_hash"] = actual_hash
        run_spec["run_id"] = str(context.get("run_id") or "standalone")
        run_spec["image_ref"] = approval_fingerprint["image_fingerprint"].get("image_id") or run_spec["image"]
        cancel_event = threading.Event()
        self._cancel_events[call_key] = cancel_event
        run_spec["cancel_event"] = cancel_event
        task = asyncio.create_task(asyncio.to_thread(self._run_container, run_spec, call_key))
        try:
            raw = await asyncio.shield(task)
        except asyncio.CancelledError:
            await _emit(event_cb, "cleanup_started", {"tool": self.name, "call_key": call_key, "reason": "cancelled"})
            await self.cancel(call_key)
            raw = await task
            raw.setdefault("events", []).append(
                ("cleanup_finished", {"tool": self.name, "call_key": call_key, "reason": "cancelled"})
            )
            raw["cancelled"] = True
        finally:
            self._cancel_events.pop(call_key, None)
            shutil.rmtree(run_spec["host_dir"], ignore_errors=True)
        if raw.get("cancelled") and "runtime_error" in raw:
            for event_type, payload in raw.pop("events", []):
                await _emit(event_cb, event_type, payload)
            return ToolResult.failed(
                "PYTHON_CANCELLED",
                "Python container was cancelled and cleanup completed.",
                retryable=False,
                output={
                    "container_runtime": "docker",
                    "image": run_spec["image"],
                    "stdout": raw.get("stdout", ""),
                    "stderr": raw.get("stderr", ""),
                    "exit_code": raw.get("exit_code"),
                    "timed_out": raw.get("timed_out", False),
                    "resource_limits": run_spec["limits_public"],
                    "approval_fingerprint": approval_fingerprint,
                    "approval_input_hash": actual_hash,
                    "output_artifact_count": 0,
                },
            )
        if "dependency_error" in raw:
            for event_type, payload in raw.pop("events", []):
                await _emit(event_cb, event_type, payload)
            return raw["dependency_error"]
        if "runtime_error" in raw:
            for event_type, payload in raw.pop("events", []):
                await _emit(event_cb, event_type, payload)
            return ToolResult.failed(
                "DOCKER_EXECUTION_ERROR",
                raw["runtime_error"],
                retryable=False,
                output={
                    "container_runtime": "docker",
                    "image": run_spec["image"],
                    "stdout": raw.get("stdout", ""),
                    "stderr": raw.get("stderr", ""),
                    "exit_code": raw.get("exit_code"),
                    "timed_out": raw.get("timed_out", False),
                    "resource_limits": run_spec["limits_public"],
                },
            )
        events = raw.pop("events", [])
        for event_type, payload in events:
            await _emit(event_cb, event_type, payload)
        cleanup_errors = [payload for event_type, payload in events if event_type == "cleanup_error"]

        artifact_ids = []
        for export in raw.pop("exports", []):
            meta = artifact_store.put_bytes(
                export["data"],
                kind="python_output",
                filename=export["filename"],
                metadata={"tool": self.name, "call_key": call_key},
            )
            artifact_ids.append(meta["artifact_id"])

        output = {
            "container_runtime": "docker",
            "image": run_spec["image"],
            "stdout": raw["stdout"],
            "stderr": raw["stderr"],
            "exit_code": raw["exit_code"],
            "timed_out": raw["timed_out"],
            "resource_limits": run_spec["limits_public"],
            "approval_fingerprint": approval_fingerprint,
            "approval_input_hash": actual_hash,
            "output_artifact_count": len(artifact_ids),
        }
        if cleanup_errors:
            return ToolResult.failed(
                "CLEANUP_FAILED",
                "Python container cleanup failed; resource state requires operator review.",
                retryable=False,
                details={"cleanup_errors": cleanup_errors},
                output=output,
            )
        if raw.get("output_error"):
            return ToolResult.failed(
                "PYTHON_OUTPUT_LIMIT",
                raw["output_error"],
                retryable=False,
                output=output,
            )
        if raw.get("cancelled"):
            return ToolResult.failed(
                "PYTHON_CANCELLED",
                "Python container was cancelled and cleanup completed.",
                retryable=False,
                output=output,
            )
        if raw["timed_out"]:
            return ToolResult.failed(
                "PYTHON_TIMEOUT",
                f"Python container exceeded {run_spec['timeout']} seconds and was stopped.",
                retryable=False,
                output=output,
            )
        if raw["exit_code"] not in (0, None):
            return ToolResult.failed(
                "PYTHON_NONZERO_EXIT",
                f"Python container exited with code {raw['exit_code']}.",
                retryable=False,
                output=output,
            )
        return ToolResult.succeeded(output, artifact_ids=artifact_ids)

    async def cancel(self, call_key: str) -> bool:
        event = self._cancel_events.get(call_key)
        if event is None:
            return False
        event.set()
        return True

    async def recover(self, run_id: str) -> None:
        def cleanup():
            client = self._docker_client()
            if client is None:
                return
            containers = client.containers.list(all=True, filters={"label": [
                "knowsource.scope=" + self._scope(), "knowsource.run_id=" + run_id]})
            for container in containers:
                container.remove(force=True)
        await asyncio.to_thread(cleanup)

    def _scope(self) -> str:
        root = str(Path(self.config.get("runtime_dir") or self.config.get("root_dir") or
                        Path.home() / ".cache/knowsource").resolve())
        return hashlib.sha256(root.encode()).hexdigest()[:24]

    def approval_fingerprint(self, args: dict[str, Any], artifact_store: Any) -> dict[str, Any]:
        parsed = PythonExecuteArgs.model_validate(args)
        input_hashes = []
        for artifact_id in parsed.input_artifact_ids:
            record = artifact_store.get(artifact_id)
            input_hashes.append(
                {
                    "artifact_id": artifact_id,
                    "content_hash": record.get("content_hash"),
                    "size": record.get("size"),
                    "filename": record.get("filename"),
                }
            )
        image = str(self.config.get("python_image", "knowsource-python:latest"))
        return {
            "code_hash": "sha256:" + hashlib.sha256(parsed.code.encode("utf-8")).hexdigest(),
            "input_hashes": input_hashes,
            "image": image,
            "image_fingerprint": self._image_fingerprint(image),
        }

    def _prepare_run(self, parsed: PythonExecuteArgs, artifact_store: Any) -> dict[str, Any] | ToolResult:
        input_files: list[tuple[str, bytes]] = []
        for artifact_id in parsed.input_artifact_ids:
            try:
                record = artifact_store.get(artifact_id)
                data = artifact_store.read_bytes(artifact_id)
            except Exception as exc:
                return ToolResult.failed("INPUT_ARTIFACT_NOT_FOUND", str(exc), retryable=False)
            name = _safe_container_filename(record.get("filename") or f"{artifact_id}.bin")
            input_files.append((f"input/{name}", data))

        image = str(self.config.get("python_image", "knowsource-python:latest"))
        image_fingerprint = self._image_fingerprint(image)
        if not image_fingerprint.get("available"):
            return ToolResult.failed(
                "DEPENDENCY_UNAVAILABLE",
                f"Docker image {image!r} is unavailable.",
                retryable=False,
                details={"image_fingerprint": image_fingerprint},
            )
        image_ref = image_fingerprint.get("image_id") or image
        timeout = float(self.config.get("python_timeout", 15.0))
        output_limit = int(self.config.get("python_output_file_limit", 1_048_576))
        total_output_limit = int(self.config.get("python_total_output_limit", 1_048_576))
        output_file_limit = int(self.config.get("python_output_file_count_limit", 20))
        stdout_limit = int(self.config.get("python_stdout_limit", 65_536))
        # Colima shares the user home, but not macOS /var/folders temporary paths.
        # Only this call's staged script and input artifacts are exposed, read-only.
        staging_root = Path(self.config.get("python_staging_root") or
                            Path.home() / ".cache/knowsource/python")
        staging_root.mkdir(parents=True, exist_ok=True)
        host_dir = Path(tempfile.mkdtemp(prefix="call-", dir=staging_root))
        host_dir.chmod(0o755)
        work_dir = host_dir / "work"
        input_dir = host_dir / "input"
        work_dir.mkdir(mode=0o755)
        input_dir.mkdir(mode=0o755)
        script = work_dir / "user_code.py"
        script.write_text(parsed.code, encoding="utf-8")
        script.chmod(0o444)
        for name, content in input_files:
            target = input_dir / Path(name).name
            target.write_bytes(content)
            target.chmod(0o444)
        return {
            "host_dir": host_dir, "work_dir": work_dir, "input_dir": input_dir,
            "image": image,
            "image_ref": image_ref,
            "timeout": timeout,
            "output_limit": output_limit,
            "total_output_limit": total_output_limit,
            "output_file_limit": output_file_limit,
            "stdout_limit": stdout_limit,
            "limits_public": {
                "network": "disabled",
                "read_only_rootfs": True,
                "cpu": "1",
                "memory": "256m",
                "memory_swap": "256m",
                "pids": 64,
                "cap_drop": ["ALL"],
                "workspace_mount": False,
                "host_binds": "task_inputs_only_readonly",
                "output_tmpfs": True,
                "output_total_limit": total_output_limit,
            },
        }

    def _docker_client(self) -> Any | None:
        factory = self.config.get("docker_client_factory")
        if factory is not None:
            return factory()
        try:
            docker = importlib.import_module("docker")
        except ModuleNotFoundError:
            return None
        try:
            # Windows 上 Docker Desktop 通过 named pipe 暴露引擎，Linux 默认走 unix socket。
            default_host = (
                "npipe:////./pipe/docker_engine"
                if platform.system() == "Windows"
                else "unix:///var/run/docker.sock"
            )
            base_url = (
                self.config.get("docker_base_url")
                or self.config.get("docker_host")
                or os.environ.get("DOCKER_HOST")
                or default_host
            )
            return docker.DockerClient(base_url=base_url)
        except Exception:
            return None

    def probe_ready(self) -> tuple[bool, str]:
        client = self._docker_client()
        if client is None:
            return False, "docker_client_unavailable"
        try:
            if hasattr(client, "ping"):
                client.ping()
        except Exception:
            return False, "docker_daemon_unavailable"
        image = str(self.config.get("python_image", "knowsource-python:latest"))
        if hasattr(client, "images"):
            try:
                client.images.get(image)
            except Exception:
                return False, "docker_image_unavailable"
        return True, "ready"

    def _image_fingerprint(self, image: str) -> dict[str, Any]:
        client = self._docker_client()
        if client is None or not hasattr(client, "images"):
            return {"image": image, "available": False}
        try:
            info = client.images.get(image)
        except Exception as exc:
            return {"image": image, "available": False, "error": exc.__class__.__name__}
        attrs = getattr(info, "attrs", {}) or {}
        repo_digests = attrs.get("RepoDigests") or []
        image_id = attrs.get("Id") or getattr(info, "id", None)
        return {"image": image, "available": True, "image_id": image_id, "repo_digests": repo_digests}

    def _run_container(self, run_spec: dict[str, Any], call_key: str) -> dict[str, Any]:
        client = self._docker_client()
        if client is None:
            return {
                "stdout": "",
                "stderr": "",
                "exit_code": None,
                "timed_out": False,
                "events": [
                    ("cleanup_started", {"tool": self.name, "call_key": call_key, "reason": "dependency_unavailable"}),
                    ("cleanup_finished", {"tool": self.name, "call_key": call_key, "reason": "dependency_unavailable"}),
                ],
                "exports": [],
                "dependency_error": ToolResult.failed(
                    "DEPENDENCY_UNAVAILABLE",
                    "Docker Python execution is unavailable; host execution is forbidden.",
                    retryable=False,
                ),
            }

        events: list[tuple[str, dict[str, Any]]] = []
        container = None
        try:
            wrapper = (
                f"timeout -k 1 {run_spec['timeout']} python -I /workspace/user_code.py > /tmp/ks_stdout 2> /tmp/ks_stderr; "
                "printf '%s' \"$?\" > /tmp/ks_exit; "
                "touch /tmp/ks_done; "
                "timeout 10 sh -c 'while [ ! -f /tmp/ks_collect_done ]; do sleep 0.2; done'"
            )
            docker = importlib.import_module("docker")
            container = client.containers.create(
                run_spec["image_ref"],
                command=["sh", "-c", wrapper],
                detach=True,
                network_disabled=True,
                read_only=True,
                user="65534:65534",
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
                mem_limit="256m",
                memswap_limit="256m",
                nano_cpus=1_000_000_000,
                pids_limit=64,
                working_dir="/",
                environment={},
                labels={"knowsource.scope": self._scope(), "knowsource.run_id": run_spec.get("run_id", "standalone"),
                        "knowsource.call_key": call_key},
                mounts=[
                    docker.types.Mount(target="/workspace", source=str(run_spec["work_dir"]),
                                       type="bind", read_only=True),
                    docker.types.Mount(target="/input", source=str(run_spec["input_dir"]),
                                       type="bind", read_only=True),
                ],
                tmpfs={
                    "/tmp": "rw,nosuid,nodev,size=32m",
                    "/output": f"rw,nosuid,nodev,size={run_spec['total_output_limit']}",
                },
            )
            self._containers[call_key] = container
            container.start()
            timed_out = False
            deadline = time.monotonic() + run_spec["timeout"]
            while time.monotonic() < deadline:
                if run_spec["cancel_event"].is_set():
                    break
                if _archive_path_exists(container, "/tmp/ks_done"):
                    break
                time.sleep(0.1)
            else:
                timed_out = True

            stdout = ""
            stderr = ""
            exit_code = None
            exports: list[dict[str, Any]] = []
            output_error = ""
            cancelled = run_spec["cancel_event"].is_set()
            if not timed_out and not cancelled:
                stdout = _read_archive_file_text(container, "/tmp/ks_stdout", run_spec["stdout_limit"])
                stderr = _read_archive_file_text(container, "/tmp/ks_stderr", run_spec["stdout_limit"])
                exit_raw = _read_archive_file_text(container, "/tmp/ks_exit", 32).strip()
                try:
                    exit_code = int(exit_raw)
                except ValueError:
                    exit_code = None
                if exit_code in {124, 137}:
                    timed_out = True
                exports, output_error = _collect_archive_outputs(
                    container,
                    "/output",
                    run_spec["output_limit"],
                    run_spec["total_output_limit"],
                    run_spec["output_file_limit"],
                )
                container.exec_run(["touch", "/tmp/ks_collect_done"])
                try:
                    container.wait(timeout=2)
                except Exception as exc:
                    events.append(("cleanup_error", {"stage": "wait_after_collect", "message": str(exc)}))

            if not timed_out and not cancelled:
                events.append(("cleanup_started", {"tool": self.name, "call_key": call_key, "reason": "completed"}))
                cleanup_events = _cleanup_container(container, remove=True, stop=False)
                events.extend((event, {**payload, "tool": self.name, "call_key": call_key, "reason": "completed"}) for event, payload in cleanup_events)
            else:
                reason = "cancelled" if cancelled else "timeout"
                events.append(("cleanup_started", {"tool": self.name, "call_key": call_key, "reason": reason}))
                cleanup_events = _cleanup_container(container, remove=True, stop=True)
                events.extend((event, {**payload, "tool": self.name, "call_key": call_key, "reason": reason}) for event, payload in cleanup_events)
            return {
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": exit_code,
                "timed_out": timed_out,
                "events": events,
                "exports": exports,
                "output_error": output_error,
                "cancelled": cancelled,
            }
        except Exception as exc:
            if container is None and _docker_dependency_error(exc):
                return {
                    "stdout": "",
                    "stderr": str(exc),
                    "exit_code": None,
                    "timed_out": False,
                    "events": [
                        ("cleanup_started", {"tool": self.name, "call_key": call_key, "reason": "dependency_unavailable"}),
                        ("cleanup_finished", {"tool": self.name, "call_key": call_key, "reason": "dependency_unavailable"}),
                    ],
                    "exports": [],
                    "dependency_error": ToolResult.failed(
                        "DEPENDENCY_UNAVAILABLE",
                        f"Docker Python execution dependency is unavailable: {exc}",
                        retryable=False,
                    ),
                }
            if container is not None:
                events.append(("cleanup_started", {"tool": self.name, "call_key": call_key, "reason": "error"}))
                cleanup_events = _cleanup_container(container, remove=True, stop=True)
                events.extend((event, {**payload, "tool": self.name, "call_key": call_key, "reason": "error"}) for event, payload in cleanup_events)
            return {
                "stdout": "",
                "stderr": str(exc),
                "exit_code": None,
                "timed_out": False,
                "events": events,
                "exports": [],
                "runtime_error": str(exc),
            }
        finally:
            self._containers.pop(call_key, None)


def _decode_limited(data: bytes | str, limit: int) -> str:
    if isinstance(data, str):
        raw = data.encode("utf-8", errors="replace")
    else:
        raw = data
    suffix = ""
    if len(raw) > limit:
        raw = raw[:limit]
        suffix = "\n[truncated]"
    return raw.decode("utf-8", errors="replace") + suffix


def _safe_container_filename(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in name)
    return cleaned.strip("._") or "input.bin"


def _archive_path_exists(container: Any, path: str) -> bool:
    try:
        return container.exec_run(["test", "-f", path])[0] == 0
    except Exception:
        return False


def _read_archive_file_text(container: Any, path: str, limit: int) -> str:
    data = _read_archive_file_bytes(container, path, limit)
    return _decode_limited(data, limit)


def _read_archive_file_bytes(container: Any, path: str, limit: int) -> bytes:
    # Docker's archive API cannot see mounted tmpfs contents. Read inside the
    # running container using a fixed command with a bounded byte count.
    code = ("import sys; from pathlib import Path; "
            "p=Path(sys.argv[1]); "
            "sys.stdout.buffer.write(p.open('rb').read(int(sys.argv[2])))")
    status, data = container.exec_run(["python", "-I", "-c", code, path, str(limit)])
    if status != 0:
        raise RuntimeError(f"Could not read container file {path}")
    return data[:limit]


def _collect_archive_outputs(
    container: Any,
    output_path: str,
    per_file_limit: int,
    total_limit: int,
    file_count_limit: int,
) -> tuple[list[dict[str, Any]], str]:
    code = """import base64,json,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
per_file,total_limit,count_limit=map(int,sys.argv[2:])
files=[]; total=0; error=''
for p in root.rglob('*'):
 if p.is_symlink() or not p.is_file(): continue
 if len(files)>=count_limit:
  error='Output file count exceeded limit'; break
 size=p.stat().st_size
 if size>per_file or total+size>total_limit:
  error='Output file size or total output limit exceeded'; break
 data=p.open('rb').read(per_file+1)
 if len(data)>per_file:
  error='Output file size limit exceeded'; break
 total+=len(data)
 files.append({'filename':p.name,'data':base64.b64encode(data).decode('ascii')})
print(json.dumps({'files':files,'error':error}))
"""
    status, data = container.exec_run(["python", "-I", "-c", code, output_path,
                                      str(per_file_limit), str(total_limit), str(file_count_limit)])
    if status != 0:
        return [], "Output collection command failed"
    if len(data) > 2 * total_limit + 8192:
        return [], "Output transfer exceeded limit"
    try:
        value = json.loads(data)
        exports = [{"filename": _safe_container_filename(row["filename"]),
                    "data": base64.b64decode(row["data"], validate=True)}
                   for row in value["files"]]
        return exports, value.get("error", "")
    except Exception:
        return [], "Output transfer could not be parsed"


def _cleanup_container(container: Any, *, remove: bool, stop: bool) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    if stop:
        try:
            container.stop(timeout=2)
        except Exception as exc:
            events.append(("cleanup_error", {"stage": "stop", "message": str(exc)}))
    if remove:
        try:
            container.remove(force=True)
        except Exception as exc:
            events.append(("cleanup_error", {"stage": "remove", "message": str(exc)}))
    if not events:
        events.append(("cleanup_finished", {"removed": remove}))
    return events


def _canonical_hash(value: dict[str, Any]) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _docker_dependency_error(exc: Exception) -> bool:
    message = str(exc).lower()
    needles = (
        "no such image",
        "image",
        "not found",
        "cannot connect",
        "connection refused",
        "is the docker daemon running",
        "permission denied",
    )
    return any(needle in message for needle in needles)


async def _emit(callback: Any, event_type: str, payload: dict[str, Any]) -> None:
    if callback is None:
        return
    result = callback(event_type, payload)
    if asyncio.iscoroutine(result):
        await result
