"""Real Docker checks, separate from the offline/mock test suite."""
import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path

from backend.app.runtime.artifacts import ArtifactStore
from backend.app.tools.python_docker import PythonDockerTool, _canonical_hash


async def validate(docker_host: str, output: Path):
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        store = ArtifactStore(Path(temp) / "artifacts")
        tool = PythonDockerTool({"docker_base_url": docker_host, "python_timeout": 2})
        events = []
        source = store.put_bytes(b"x\n3\n4\n", "csv", "input.csv")
        cases = [
            ("csv_and_isolation", """import os,csv,json,socket
from pathlib import Path
assert os.getuid() == 65534
assert not Path('/var/run/docker.sock').exists()
assert not Path('/Users').exists()
try:
 Path('/input/input.csv').write_text('tampered')
 raise AssertionError('input was writable')
except OSError: pass
try:
 socket.create_connection(('1.1.1.1', 443), timeout=.3)
 raise AssertionError('network was reachable')
except OSError: pass
value = sum(int(r['x']) for r in csv.DictReader(open('/input/input.csv')))
Path('/output/result.json').write_text(json.dumps({'sum':value}))
print(json.dumps({'sum':value, 'uid':os.getuid()}))
""", [source["artifact_id"]], "succeeded"),
            ("timeout", "while True: pass", [], "PYTHON_TIMEOUT"),
            ("failing_code", "raise ValueError('controlled error')", [], "PYTHON_NONZERO_EXIT"),
            ("output_bound", "from pathlib import Path\nPath('/output/large.bin').write_bytes(b'x'*2000000)", [],
             "failure"),
        ]
        for case_id, code, inputs, expected in cases:
            args = {"code": code, "input_artifact_ids": inputs}
            context = {"approved": True, "artifact_store": store, "call_key": case_id,
                       "approval_input_hash": _canonical_hash(tool.approval_fingerprint(args, store)),
                       "event_callback": lambda kind, value: events.append({"type": kind, "payload": value})}
            result = await tool.execute(args, context)
            passed = (result.status == expected if expected == "succeeded" else
                      result.status == "failed" if expected == "failure" else
                      result.error is not None and result.error.code == expected)
            if case_id == "csv_and_isolation":
                passed = passed and bool(result.artifact_ids)
                passed = passed and any(json.loads(store.read_bytes(i))["sum"] == 7 for i in result.artifact_ids)
            rows.append({"id": case_id, "passed": passed, "result": result.model_dump()})
        args = {"code": "while True: pass", "input_artifact_ids": []}
        context = {"approved": True, "artifact_store": store, "call_key": "cancel",
                   "approval_input_hash": _canonical_hash(tool.approval_fingerprint(args, store))}
        task = asyncio.create_task(tool.execute(args, context))
        deadline = time.monotonic() + 3
        while "cancel" not in tool._containers and time.monotonic() < deadline:
            await asyncio.sleep(.05)
        started = time.monotonic()
        task.cancel()
        result = await task
        rows.append({"id": "cancel", "passed": bool(result.error and result.error.code == "PYTHON_CANCELLED"),
                     "cleanup_seconds": round(time.monotonic() - started, 3), "result": result.model_dump()})
        remaining = await asyncio.to_thread(tool._docker_client().containers.list,
                                             filters={"ancestor": "knowsource-python:latest"})
        rows.append({"id": "no_remaining_containers", "passed": not remaining,
                     "remaining_ids": [c.id for c in remaining]})
    report = {"mode": "real_docker", "total": len(rows),
              "passed": sum(row["passed"] for row in rows), "rows": rows, "events": events}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"total": report["total"], "passed": report["passed"], "output": str(output)}))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--docker-host", default="unix:///var/run/docker.sock")
    parser.add_argument("--output", type=Path, default=Path(".trae/runs/docker-acceptance.json"))
    args = parser.parse_args()
    raise SystemExit(asyncio.run(validate(args.docker_host, args.output)))
