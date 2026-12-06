"""Unified KnowSource tool gateway."""
from __future__ import annotations

import time
from typing import Any

from pydantic import ValidationError

from .artifacts import FileArtifactStore
from .browser import BrowserToolManager
from .knowledge import LocalSearchTool
from .protocol import ToolResult, ToolSpec
from .python_docker import PythonDockerTool
from .web import WebSearchTool


class ToolGateway:
    """Protocol entry point used by the runtime/API layer.

    Signature:
        ToolGateway(kb, artifact_store, config=None)
        capabilities() -> list[dict]
        spec(name) -> dict
        async execute(name, args, context) -> dict
    """

    def __init__(self, kb: Any, artifact_store: Any = None, config: Any = None) -> None:
        self.kb = kb
        self.config = _config_to_dict(config)
        self.artifact_store = artifact_store or self.config.get("artifact_store") or FileArtifactStore(
            self.config.get("artifact_root")
        )
        self.config["artifact_store"] = self.artifact_store
        self.local_search = LocalSearchTool(kb)
        self.web_search = WebSearchTool(self.config)
        self.python_execute = PythonDockerTool(self.config)
        self.browser = BrowserToolManager(self.config)
        self._probe_cache: dict[str, tuple[float, bool, str]] = {}
        self._tools = {
            "local_search": self.local_search,
            "web_search": self.web_search,
            "python_execute": self.python_execute,
        }

    def capabilities(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "capability": spec.capability,
                "effect_type": spec.effect_type,
                "timeout": spec.timeout,
                "ready": ready,
                "status": status,
            }
            for spec in self._spec_models().values()
            for ready, status in [self._probe(spec.name)]
        ]

    def spec(self, name: str) -> dict[str, Any]:
        specs = self._spec_models()
        if name not in specs:
            raise KeyError(name)
        return specs[name].model_dump()

    async def execute(self, name: str, args: dict[str, Any], context: dict[str, Any] | None = None) -> dict[str, Any]:
        context = dict(context or {})
        context.setdefault("artifact_store", self.artifact_store)
        if name in self._tools:
            try:
                result = await self._tools[name].execute(args, context)
            except ValidationError as exc:
                result = ToolResult.failed("VALIDATION_ERROR", str(exc), retryable=False)
            except Exception as exc:
                result = ToolResult.failed("TOOL_EXECUTION_ERROR", str(exc), retryable=False)
            return result.model_dump()
        if name.startswith("browser_"):
            try:
                result = await self.browser.execute(name, args, context)
            except ValidationError as exc:
                result = ToolResult.failed("VALIDATION_ERROR", str(exc), retryable=False)
            except Exception as exc:
                result = ToolResult.failed("BROWSER_TOOL_ERROR", str(exc), retryable=True)
            return result.model_dump()
        return ToolResult.failed(
            "UNKNOWN_TOOL",
            f"Unknown tool {name!r}; no command was executed.",
            retryable=False,
        ).model_dump()

    async def handoff(self, session_id: str) -> dict[str, Any]:
        return await self.browser.handoff(session_id)

    async def continue_session(self, session_id: str) -> dict[str, Any]:
        return await self.browser.continue_session(session_id)

    async def sessioninfo(self, session_id: str | None = None) -> dict[str, Any]:
        return await self.browser.sessioninfo(session_id)

    async def close(self) -> None:
        await self.browser.close()

    async def recover_python(self, run_id: str) -> None:
        await self.python_execute.recover(run_id)

    async def cancel_python(self, call_key: str) -> bool:
        return await self.python_execute.cancel(call_key)

    def approval_fingerprint(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name != "python_execute":
            raise KeyError(f"approval_fingerprint is only defined for python_execute, got {name!r}")
        return self.python_execute.approval_fingerprint(args, self.artifact_store)

    def _spec_models(self) -> dict[str, ToolSpec]:
        specs = {name: tool.spec() for name, tool in self._tools.items()}
        specs.update(self.browser.specs())
        return specs

    def _probe(self, name: str) -> tuple[bool, str]:
        ttl = float(self.config.get("capability_probe_ttl", 60.0))
        now = time.monotonic()
        cached = self._probe_cache.get(name)
        if cached and now - cached[0] <= ttl:
            return cached[1], cached[2]
        ready, status = self._detect(name)
        self._probe_cache[name] = (now, ready, status)
        return ready, status

    def _detect(self, name: str) -> tuple[bool, str]:
        if name == "local_search":
            ready = self.kb is not None and hasattr(self.kb, "retriever")
            return ready, "ready" if ready else "unavailable"
        if name == "web_search":
            if self.config.get("tavily_api_key") or self.config.get("tavily_replay_path"):
                return True, "ready"
            return False, "unconfigured"
        if name == "python_execute":
            return self.python_execute.probe_ready()
        if name.startswith("browser_"):
            return self.browser.probe_ready()
        return False, "unavailable"


def _config_to_dict(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "model_dump"):
        return dict(config.model_dump())
    if hasattr(config, "__dict__"):
        return dict(config.__dict__)
    return {}
