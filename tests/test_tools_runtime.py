from __future__ import annotations

import asyncio
import base64
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from backend.app.tools.artifacts import FileArtifactStore
from backend.app.tools.python_docker import PythonDockerTool, _canonical_hash


def _tar_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o444
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeImage:
    id = "sha256:approved-image-id"
    attrs = {"Id": id, "RepoDigests": ["knowsource-python@sha256:repo"]}


class FakeImages:
    def get(self, image):
        return FakeImage()


class FakeContainer:
    def __init__(self, output_stat_size: int = 128):
        self.output_stat_size = output_stat_size
        self.root_archive = b""
        self.tmp_archive = b""
        self.started = False
        self.removed = False
        self.stopped = False

    def put_archive(self, path, data):
        if path == "/":
            self.root_archive = data
        elif path == "/tmp":
            self.tmp_archive = data
        return True

    def start(self):
        self.started = True

    def exec_run(self, command):
        if command[0] in {"test", "touch"}:
            return (0, b"")
        if command[4] == "/tmp/ks_exit":
            return (0, b"0")
        if command[4] == "/tmp/ks_stdout":
            return (0, b'{"sum": 7}\n')
        if command[4] == "/tmp/ks_stderr":
            return (0, b"")
        if command[4] == "/output":
            return (0, json.dumps({"files": [{"filename": "result.json",
                "data": base64.b64encode(b'{"sum": 7}').decode()}],
                "error": "Output limit exceeded" if self.output_stat_size > 100000 else ""}).encode())
        return (0, b"")

    def get_archive(self, path):
        if path == "/tmp/ks_done":
            return [ _tar_bytes({"ks_done": b""}) ], {"size": 1024}
        if path == "/tmp/ks_stdout":
            return [ _tar_bytes({"ks_stdout": b'{"sum": 7}\n'}) ], {"size": 1024}
        if path == "/tmp/ks_stderr":
            return [ _tar_bytes({"ks_stderr": b""}) ], {"size": 1024}
        if path == "/tmp/ks_exit":
            return [ _tar_bytes({"ks_exit": b"0"}) ], {"size": 1024}
        if path == "/output":
            return [ _tar_bytes({"output/result.json": b'{"sum": 7}'}) ], {"size": self.output_stat_size}
        raise RuntimeError(path)

    def wait(self, timeout=None):
        return {"StatusCode": 0}

    def stop(self, timeout=2):
        self.stopped = True

    def remove(self, force=True):
        self.removed = force


class FakeContainers:
    def __init__(self, holder, output_stat_size=128):
        self.holder = holder
        self.output_stat_size = output_stat_size

    def create(self, image, **kwargs):
        container = FakeContainer(output_stat_size=self.output_stat_size)
        self.holder["container"] = container
        self.holder["image"] = image
        self.holder["kwargs"] = kwargs
        return container


class FakeClient:
    def __init__(self, holder, output_stat_size=128):
        self.images = FakeImages()
        self.containers = FakeContainers(holder, output_stat_size=output_stat_size)

    def ping(self):
        return True


class DockerRuntimeTests(unittest.TestCase):
    def test_docker_create_exposes_only_readonly_task_inputs_and_pins_image_id(self) -> None:
        holder = {}
        with tempfile.TemporaryDirectory() as tmp:
            store = FileArtifactStore(tmp)
            input_record = store.put_bytes(b"x\n3\n4\n", "csv", "input.csv")
            tool = PythonDockerTool({"docker_client_factory": lambda: FakeClient(holder)})
            args = {"code": "print('ok')", "input_artifact_ids": [input_record["artifact_id"]]}
            fingerprint = tool.approval_fingerprint(args, store)
            result = asyncio.run(
                tool.execute(
                    args,
                    {
                        "approved": True,
                        "artifact_store": store,
                        "approval_input_hash": _canonical_hash(fingerprint),
                        "call_key": "archive-ok",
                    },
                )
            )
            exported = [store.read_bytes(artifact_id) for artifact_id in result.artifact_ids]

        self.assertEqual(result.status, "succeeded")
        self.assertEqual(holder["image"], "sha256:approved-image-id")
        mounts = holder["kwargs"]["mounts"]
        self.assertEqual({m["Target"] for m in mounts}, {"/input", "/workspace"})
        self.assertTrue(all(m["ReadOnly"] for m in mounts))
        for mount in mounts:
            # 宿主机挂载源路径按平台分隔符拼接（Docker Desktop on Windows 为盘符路径），
            # 因此校验路径部件与 call- 前缀，而不是写死 POSIX 分隔符。
            source_parts = Path(mount["Source"]).parts
            self.assertIn(".cache", source_parts)
            self.assertIn("knowsource", source_parts)
            self.assertIn("python", source_parts)
            self.assertTrue(any(part.startswith("call-") for part in source_parts))
        self.assertTrue(holder["kwargs"]["network_disabled"])
        self.assertTrue(holder["kwargs"]["read_only"])
        self.assertEqual(holder["kwargs"]["user"], "65534:65534")
        self.assertIn("/output", holder["kwargs"]["tmpfs"])
        self.assertFalse(holder["container"].root_archive)
        self.assertEqual(exported, [b'{"sum": 7}'])

    def test_oversized_output_returns_limit_failure(self) -> None:
        holder = {}
        with tempfile.TemporaryDirectory() as tmp:
            store = FileArtifactStore(tmp)
            tool = PythonDockerTool(
                {
                    "docker_client_factory": lambda: FakeClient(holder, output_stat_size=999999),
                    "python_total_output_limit": 16,
                }
            )
            args = {"code": "print('ok')", "input_artifact_ids": []}
            fingerprint = tool.approval_fingerprint(args, store)
            result = asyncio.run(
                tool.execute(
                    args,
                    {
                        "approved": True,
                        "artifact_store": store,
                        "approval_input_hash": _canonical_hash(fingerprint),
                        "call_key": "archive-too-big",
                    },
                )
            )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error.code, "PYTHON_OUTPUT_LIMIT")


if __name__ == "__main__":
    unittest.main()
