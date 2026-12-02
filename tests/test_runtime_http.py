"""HTTP/SSE contract checks against real durable storage, without online services."""
import json
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.runtime.artifacts import ArtifactStore
from backend.app.runtime.repository import Repository
from backend.app.runtime_http import create_runtime_router


class HttpContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Repository(Path(self.temp.name))
        self.artifacts = ArtifactStore(Path(self.temp.name) / "artifacts")
        repo = self.repo

        class Manager:
            async def submit(self, request):
                return repo.create_run(request)

            def get_detail(self, run_id):
                return repo.get_run(run_id)

        app = FastAPI()
        app.include_router(create_runtime_router(Manager(), repo, self.artifacts, None,
                                                {"browser_base_url": "http://127.0.0.1:8000"}))
        self.client = TestClient(app)

    def request(self, key="http-test"):
        return {"goal": "出差住宿标准", "preset": "workflow", "request_key": key}

    def test_create_and_list_and_detail(self):
        response = self.client.post("/api/runs", json=self.request())
        self.assertEqual(response.status_code, 202)
        run_id = response.json()["run_id"]
        repeated = self.client.post("/api/runs", json=self.request())
        self.assertEqual(repeated.json()["run_id"], run_id)
        self.assertEqual(len(self.client.get("/api/runs").json()), 1)
        self.assertEqual(self.client.get(f"/api/runs/{run_id}").json()["goal"], "出差住宿标准")

    def test_budget_cannot_forge_usage_or_be_negative(self):
        for budget in ({"tokens": 0}, {"max_tool_calls": -1}):
            response = self.client.post("/api/runs", json={**self.request(), "budget": budget})
            self.assertEqual(response.status_code, 422)

    def test_sse_cursor_header_and_after_do_not_repeat_events(self):
        run = self.repo.create_run(self.request())
        run_id = run["run_id"]
        self.repo.append_event(run_id, "test_event", {"message": "persisted"})
        self.repo.update_run(run_id, {"status": "completed"})
        all_events = self.repo.list_events(run_id, after=0)
        cursor = all_events[-2]["seq"]
        response = self.client.get(f"/api/runs/{run_id}/stream?after=0",
                                   headers={"Last-Event-ID": str(cursor)})
        data = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertEqual([e["seq"] for e in data], [all_events[-1]["seq"]])
        self.assertTrue(all(e["run_id"] == run_id for e in data))

    def test_event_history_is_paginated_and_artifact_download_is_exact(self):
        run = self.repo.create_run(self.request())
        for i in range(4):
            self.repo.append_event(run["run_id"], "test", {"i": i})
        response = self.client.get(f"/api/runs/{run['run_id']}/events?after=1&limit=2")
        self.assertEqual(len(response.json()), 2)
        self.assertTrue(all(e["seq"] > 1 for e in response.json()))
        artifact = self.artifacts.put_bytes(b"test output", "text", "result.txt")
        self.assertEqual(self.client.get(f"/api/artifacts/{artifact['artifact_id']}").content, b"test output")
