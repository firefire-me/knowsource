"""Tavily-backed web search with explicit live/replay status."""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..settings import PROJECT_ROOT
from .protocol import ToolResult, ToolSpec


class WebSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    include_domains: list[str] = Field(default_factory=list)
    max_results: int = Field(default=5, ge=1, le=10)
    search_depth: Literal["basic", "advanced"] = "basic"


class WebSearchTool:
    name = "web_search"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            input_schema=WebSearchArgs.model_json_schema(),
            output_schema={
                "type": "object",
                "properties": {
                    "search_mode": {"enum": ["live", "replay"]},
                    "results": {"type": "array"},
                    "query": {"type": "string"},
                },
                "required": ["search_mode", "results", "query"],
            },
            capability="Search public web evidence via Tavily or explicit frozen replay fixtures.",
            effect_type="read_only",
            timeout=float(self.config.get("tavily_timeout", 20.0)),
        )

    async def execute(self, args: dict[str, Any], context: dict[str, Any]) -> ToolResult:
        try:
            parsed = WebSearchArgs.model_validate(args)
            query = parsed.query.strip()
            if not query:
                raise ValueError("query cannot be blank")
        except Exception as exc:
            return ToolResult.failed("VALIDATION_ERROR", str(exc), retryable=False)

        source_mode = context.get("source_mode") or self.config.get("source_mode") or "live"
        if source_mode == "replay":
            return await asyncio.to_thread(self._execute_replay, parsed)
        if source_mode != "live":
            return ToolResult.failed(
                "UNSUPPORTED_SOURCE_MODE",
                f"web_search supports source_mode live or replay, got {source_mode!r}.",
                retryable=False,
            )
        return await asyncio.to_thread(self._execute_live, parsed)

    def _execute_replay(self, parsed: WebSearchArgs) -> ToolResult:
        fixture_path = Path(
            self.config.get("tavily_replay_path")
            or PROJECT_ROOT / "fixtures" / "web" / "tavily_replay.json"
        )
        if not fixture_path.exists():
            return ToolResult.failed(
                "REPLAY_FIXTURE_MISSING",
                f"Tavily replay fixture not found: {fixture_path}",
                retryable=False,
            )
        data = json.loads(fixture_path.read_text(encoding="utf-8"))
        rows = data.get("queries", {}).get(parsed.query)
        matched_fixture = rows is not None
        rows = self._filter_domains(rows or [], parsed.include_domains)[: parsed.max_results]
        return self._result_from_rows(
            parsed,
            rows,
            search_mode="replay",
            extra_output={
                "replay_fixture": str(fixture_path),
                "replay_notice": "Frozen fixture result; not a live Tavily response.",
                "fixture_matched": matched_fixture,
                "frozen": True,
            },
        )

    def _execute_live(self, parsed: WebSearchArgs) -> ToolResult:
        api_key = self.config.get("tavily_api_key")
        if not api_key:
            return ToolResult.failed(
                "DEPENDENCY_UNAVAILABLE",
                "Tavily live search is not configured. Provide TAVILY_API_KEY through server config, not tool args.",
                retryable=False,
                output={"search_mode": "live", "configured": False},
            )
        endpoint = self.config.get("tavily_endpoint", "https://api.tavily.com/search")
        payload = {
            "query": parsed.query,
            "include_domains": parsed.include_domains,
            "max_results": parsed.max_results,
            "search_depth": parsed.search_depth,
            "include_answer": False,
            "include_raw_content": False,
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=float(self.config.get("tavily_timeout", 20.0))) as response:
                body = response.read(int(self.config.get("tavily_response_limit", 2_000_000)))
        except urllib.error.HTTPError as exc:
            retryable = exc.code in (408, 409, 425, 429, 500, 502, 503, 504)
            code = "TAVILY_AUTH_OR_QUOTA" if exc.code in (401, 403) else "TAVILY_HTTP_ERROR"
            return ToolResult.failed(code, f"Tavily HTTP {exc.code}", retryable=retryable)
        except (urllib.error.URLError, TimeoutError) as exc:
            return ToolResult.failed("TAVILY_NETWORK_ERROR", str(exc), retryable=True)
        try:
            data = json.loads(body.decode("utf-8"))
        except Exception as exc:
            return ToolResult.failed("TAVILY_BAD_RESPONSE", str(exc), retryable=False)
        return self._result_from_rows(
            parsed,
            self._filter_domains(data.get("results", []), parsed.include_domains)[: parsed.max_results],
            search_mode="live",
            extra_output={"configured": True},
        )

    @staticmethod
    def _filter_domains(rows: list[dict[str, Any]], include_domains: list[str]) -> list[dict[str, Any]]:
        if not include_domains:
            return list(rows)
        allowed = {domain.lower().strip() for domain in include_domains if domain.strip()}
        filtered = []
        for row in rows:
            host = urlparse_host(str(row.get("url") or ""))
            if any(host == domain or host.endswith("." + domain) for domain in allowed):
                filtered.append(row)
        return filtered

    def _result_from_rows(
        self,
        parsed: WebSearchArgs,
        rows: list[dict[str, Any]],
        *,
        search_mode: Literal["live", "replay"],
        extra_output: dict[str, Any] | None = None,
    ) -> ToolResult:
        retrieved_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        results = []
        evidence = []
        for row in rows:
            url = str(row.get("url") or "")
            content = str(row.get("content") or row.get("snippet") or "")
            title = str(row.get("title") or url)
            digest = hashlib.sha256((url + "\n" + content).encode("utf-8")).hexdigest()
            normalized = {
                "title": title,
                "url": url,
                "content": content,
                "score": row.get("score"),
                "published_date": row.get("published_date"),
            }
            results.append(normalized)
            evidence.append(
                {
                    "source_type": "web",
                    "locator": url,
                    "quote": content[:2000],
                    "content_hash": f"sha256:{digest}",
                    "retrieved_at": retrieved_at,
                    "snapshot_id": None,
                    "metadata": {
                        "title": title,
                        "published_date": row.get("published_date"),
                        "search_mode": search_mode,
                    },
                }
            )
        output = {
            "search_mode": search_mode,
            "query": parsed.query,
            "include_domains": parsed.include_domains,
            "max_results": parsed.max_results,
            "search_depth": parsed.search_depth,
            "results": results,
        }
        output.update(extra_output or {})
        if not results:
            output["notice"] = (
                "No external evidence returned."
                if search_mode == "live"
                else "No matching frozen replay evidence for this query/domain filter."
            )
        return ToolResult.succeeded(output, evidence=evidence)


def urlparse_host(url: str) -> str:
    try:
        return (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:
        return ""
