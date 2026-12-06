"""Playwright browser atomic tools.

The implementation is intentionally direct: no scripted replay pretends to be
real browser work.  Without Playwright/Chrome it returns a clear dependency
error and leaves the run recoverable.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import ipaddress
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

from .artifacts import get_artifact_store
from .protocol import ToolResult, ToolSpec


class BrowserOpenArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1)
    session_id: str | None = None
    allowed_domains: list[str] = Field(default_factory=list)


class BrowserSessionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str


class BrowserTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_id: str | None = None
    role: str | None = None
    name: str | None = None
    record: str | None = None


class BrowserActionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    observation_id: str
    target: BrowserTarget


class BrowserFillArgs(BrowserActionArgs):
    value: str


class BrowserExtractArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    observation_id: str | None = None
    selector: str | None = None


@dataclass
class BrowserSession:
    session_id: str
    run_id: str | None
    context: Any
    page: Any
    state: Literal["agent_control", "manual_control", "needs_observe", "closed"] = "agent_control"
    observation_id: str | None = None
    observation_version: int = 0
    observed_page_version: int = 0
    observed_dom_version: int = 0
    page_version: int = 0
    targets: list[dict[str, Any]] = field(default_factory=list)
    allowed_domains: set[str] = field(default_factory=set)
    local_origins: set[str] = field(default_factory=set)
    current_origin: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class BrowserToolManager:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._playwright = None
        self._browser = None
        self._sessions: dict[str, BrowserSession] = {}
        self._lock = asyncio.Lock()
        self._probe_cache: tuple[float, tuple[bool, str]] | None = None

    def specs(self) -> dict[str, ToolSpec]:
        return {
            "browser_open": ToolSpec(
                name="browser_open",
                input_schema=BrowserOpenArgs.model_json_schema(),
                output_schema={"type": "object"},
                capability="Open an allowed URL in local Chrome and return a dynamic observation.",
                effect_type="read_only",
                timeout=20.0,
            ),
            "browser_observe": ToolSpec(
                name="browser_observe",
                input_schema=BrowserSessionArgs.model_json_schema(),
                output_schema={"type": "object"},
                capability="Observe current page, controls, URL, and screenshot artifact.",
                effect_type="read_only",
                timeout=10.0,
            ),
            "browser_fill": ToolSpec(
                name="browser_fill",
                input_schema=BrowserFillArgs.model_json_schema(),
                output_schema={"type": "object"},
                capability="Fill a uniquely validated target from the current observation.",
                effect_type="requires_approval",
                timeout=10.0,
            ),
            "browser_click": ToolSpec(
                name="browser_click",
                input_schema=BrowserActionArgs.model_json_schema(),
                output_schema={"type": "object"},
                capability="Click a uniquely validated target from the current observation.",
                effect_type="requires_approval",
                timeout=10.0,
            ),
            "browser_extract": ToolSpec(
                name="browser_extract",
                input_schema=BrowserExtractArgs.model_json_schema(),
                output_schema={"type": "object"},
                capability="Extract visible text from the current browser page.",
                effect_type="read_only",
                timeout=10.0,
            ),
        }

    def available(self) -> bool:
        try:
            return importlib.util.find_spec("playwright.async_api") is not None
        except ModuleNotFoundError:
            return False

    def probe_ready(self) -> tuple[bool, str]:
        # sync_playwright() 每次都会拉起一个 Node driver 子进程（约 0.6s），
        # Chrome 就绪状态不会秒级变化，按 TTL 缓存避免 capabilities 轮询反复起停进程。
        ttl = float(self.config.get("browser_probe_ttl", 60.0))
        now = time.monotonic()
        if self._probe_cache is not None and now - self._probe_cache[0] <= ttl:
            return self._probe_cache[1]
        result = self._detect_ready()
        self._probe_cache = (now, result)
        return result

    def _detect_ready(self) -> tuple[bool, str]:
        if not self.available():
            return False, "playwright_unavailable"
        configured = self.config.get("browser_executable_path")
        candidates = [
            configured,
            shutil.which("google-chrome"),
            shutil.which("chrome"),
            shutil.which("chromium"),
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        ]
        if any(path for path in candidates if path and Path(str(path)).exists()):
            return True, "ready"
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as playwright:
                if Path(playwright.chromium.executable_path).exists():
                    return True, "ready"
        except Exception:
            pass
        return False, "chrome_unavailable"

    async def execute(self, name: str, args: dict[str, Any], context: dict[str, Any]) -> ToolResult:
        if name == "browser_open":
            return await self.open(args, context)
        if name == "browser_observe":
            parsed = BrowserSessionArgs.model_validate(args)
            return await self.observe(parsed.session_id, context, require_agent=False)
        if name == "browser_fill":
            parsed = BrowserFillArgs.model_validate(args)
            return await self.fill(parsed, context)
        if name == "browser_click":
            parsed = BrowserActionArgs.model_validate(args)
            return await self.click(parsed, context)
        if name == "browser_extract":
            parsed = BrowserExtractArgs.model_validate(args)
            return await self.extract(parsed, context)
        return ToolResult.failed("UNKNOWN_TOOL", f"Unknown browser tool {name}", retryable=False)

    async def open(self, args: dict[str, Any], context: dict[str, Any]) -> ToolResult:
        try:
            parsed = BrowserOpenArgs.model_validate(args)
        except Exception as exc:
            return ToolResult.failed("VALIDATION_ERROR", str(exc), retryable=False)
        if not self.available():
            return ToolResult.failed(
                "DEPENDENCY_UNAVAILABLE",
                "Playwright is not installed, so real browser tools cannot run. No replay was used.",
                retryable=False,
            )
        policy = self._policy(parsed.allowed_domains, context)
        allowed, reason = _url_allowed(parsed.url, policy["local_origins"], policy["external_domains"])
        if not allowed:
            return ToolResult.blocked("BROWSER_URL_BLOCKED", reason, retryable=False)

        async with self._lock:
            try:
                browser = await self._ensure_browser()
                context_obj = await browser.new_context(service_workers="block")
                page = await context_obj.new_page()
                session_id = parsed.session_id or f"br_{int(time.time() * 1000)}"
                session = BrowserSession(
                    session_id=session_id,
                    run_id=context.get("run_id"),
                    context=context_obj,
                    page=page,
                    allowed_domains=set(policy["external_domains"]),
                    local_origins=set(policy["local_origins"]),
                )
                await self._install_request_policy(session)
                await self._install_page_handlers(session, page)
                self._sessions[session_id] = session
                await page.goto(parsed.url, wait_until="domcontentloaded", timeout=15_000)
                if _origin(parsed.url) in session.local_origins:
                    await page.wait_for_load_state("networkidle", timeout=15_000)
            except Exception as exc:
                if _browser_dependency_error(exc):
                    return ToolResult.failed(
                        "DEPENDENCY_UNAVAILABLE",
                        f"Real browser dependency is unavailable: {exc}. No replay was used.",
                        retryable=False,
                    )
                return ToolResult.failed("BROWSER_OPEN_FAILED", str(exc), retryable=False)
        return await self.observe(session_id, context, require_agent=False)

    async def observe(self, session_id: str, context: dict[str, Any], require_agent: bool = True) -> ToolResult:
        session = self._sessions.get(session_id)
        guard = self._session_guard(session, require_agent=require_agent)
        if guard is not None:
            return guard
        assert session is not None
        async with session.lock:
            guard = self._session_guard(session, require_agent=require_agent)
            if guard is not None:
                return guard
            run_guard = self._run_guard(session, context)
            if run_guard is not None:
                return run_guard
            try:
                observation = await self._observe(session, context)
            except Exception as exc:
                return ToolResult.failed("BROWSER_OBSERVE_FAILED", str(exc), retryable=True)
        return ToolResult.succeeded(observation["output"], artifact_ids=observation["artifact_ids"])

    async def fill(self, parsed: BrowserFillArgs, context: dict[str, Any]) -> ToolResult:
        session = self._sessions.get(parsed.session_id)
        if session is None:
            return ToolResult.failed("BROWSER_SESSION_NOT_FOUND", "Browser session not found.", retryable=False)
        async with session.lock:
            blocked = await self._action_allowed(parsed.session_id, parsed.observation_id, context)
            if blocked is not None:
                return blocked
            target = await self._resolve_target(session, parsed.target)
            if isinstance(target, ToolResult):
                return target
            try:
                await session.page.locator(target["selector"]).fill(parsed.value)
                self._invalidate_observation(session, state="needs_observe")
                observation = await self._observe(session, context)
                return ToolResult.succeeded(observation["output"], artifact_ids=observation["artifact_ids"])
            except Exception as exc:
                self._invalidate_observation(session, state="needs_observe")
                return ToolResult.failed("BROWSER_FILL_FAILED", str(exc), retryable=True)

    async def click(self, parsed: BrowserActionArgs, context: dict[str, Any]) -> ToolResult:
        session = self._sessions.get(parsed.session_id)
        if session is None:
            return ToolResult.failed("BROWSER_SESSION_NOT_FOUND", "Browser session not found.", retryable=False)
        async with session.lock:
            blocked = await self._action_allowed(parsed.session_id, parsed.observation_id, context)
            if blocked is not None:
                return blocked
            target = await self._resolve_target(session, parsed.target)
            if isinstance(target, ToolResult):
                return target
            effect_started = False
            submission_key = None
            try:
                if parsed.target.name == "提交申请":
                    submission_key = await session.page.locator("input[name='submission_key']").input_value()
                effect_started = True
                await session.page.locator(target["selector"]).click()
                self._invalidate_observation(session, state="needs_observe")
                try:
                    await session.page.wait_for_load_state("domcontentloaded", timeout=3_000)
                except Exception:
                    pass
                if submission_key:
                    import json
                    receipt = session.page.locator(
                        ".success-box[data-submission-key=" + json.dumps(submission_key) + "]")
                    await receipt.wait_for(state="visible", timeout=10_000)
                    expense_id = await receipt.get_attribute("data-record-id")
                observation = await self._observe(session, context)
                if submission_key:
                    observation["output"].update({"submission_key": submission_key, "expense_id": expense_id})
                return ToolResult.succeeded(observation["output"], artifact_ids=observation["artifact_ids"])
            except Exception as exc:
                self._invalidate_observation(session, state="needs_observe")
                return ToolResult.failed(
                    "UNKNOWN_EFFECT" if effect_started and submission_key else "BROWSER_CLICK_FAILED",
                    str(exc), retryable=False,
                    details={"effect_started": effect_started, "submission_key": submission_key},
                    output={"session_id": parsed.session_id, "state": "needs_observe",
                            "submission_key": submission_key},
                )

    async def extract(self, parsed: BrowserExtractArgs, context: dict[str, Any]) -> ToolResult:
        session = self._sessions.get(parsed.session_id)
        guard = self._session_guard(session, require_agent=False)
        if guard is not None:
            return guard
        assert session is not None
        async with session.lock:
            guard = self._session_guard(session, require_agent=False)
            if guard is not None:
                return guard
            run_guard = self._run_guard(session, context)
            if run_guard is not None:
                return run_guard
            if parsed.observation_id and parsed.observation_id != session.observation_id:
                return ToolResult.blocked("STALE_OBSERVATION", "observation_id is no longer current.", retryable=True)
            try:
                if parsed.selector:
                    text = await session.page.locator(parsed.selector).inner_text(timeout=3_000)
                else:
                    text = await session.page.locator("body").inner_text(timeout=3_000)
                return ToolResult.succeeded(
                    {
                        "session_id": parsed.session_id,
                        "observation_id": session.observation_id,
                        "url": session.page.url,
                        "state": session.state,
                        "text": text[:20_000],
                    }
                )
            except Exception as exc:
                return ToolResult.failed("BROWSER_EXTRACT_FAILED", str(exc), retryable=True)

    async def handoff(self, session_id: str) -> dict[str, Any]:
        session = self._sessions.get(session_id)
        if session is None:
            return {"status": "missing", "session_id": session_id}
        async with session.lock:
            self._invalidate_observation(session, state="manual_control")
            return {"status": session.state, "session_id": session_id}

    async def continue_session(self, session_id: str) -> dict[str, Any]:
        session = self._sessions.get(session_id)
        if session is None:
            return {"status": "missing", "session_id": session_id}
        async with session.lock:
            self._invalidate_observation(session, state="needs_observe")
            return {"status": session.state, "session_id": session_id}

    async def sessioninfo(self, session_id: str | None = None) -> dict[str, Any]:
        if session_id is not None:
            session = self._sessions.get(session_id)
            if session is None:
                return {"status": "missing", "session_id": session_id}
            return _session_public(session)
        return {"sessions": [_session_public(session) for session in self._sessions.values()]}

    async def restore_session(self, session_id: str, url: str, context: dict[str, Any]) -> dict[str, Any]:
        policy = self._policy([], context)
        allowed, reason = _url_allowed(url, policy["local_origins"], policy["external_domains"])
        if not allowed:
            return {"status": "blocked", "session_id": session_id, "error": reason}
        if not self.available():
            return {"status": "failed", "session_id": session_id, "error": "playwright_unavailable"}
        async with self._lock:
            browser = await self._ensure_browser()
            context_obj = await browser.new_context(service_workers="block")
            page = await context_obj.new_page()
            session = BrowserSession(
                session_id=session_id,
                run_id=context.get("run_id"),
                context=context_obj,
                page=page,
                state="needs_observe",
                allowed_domains=set(policy["external_domains"]),
                local_origins=set(policy["local_origins"]),
            )
            await self._install_request_policy(session)
            await self._install_page_handlers(session, page)
            self._sessions[session_id] = session
            await page.goto(url, wait_until="domcontentloaded", timeout=15_000)
            self._invalidate_observation(session, state="needs_observe")
        return {"status": "needs_observe", "session_id": session_id, "url": url}

    async def close(self) -> None:
        sessions = list(self._sessions.values())
        self._sessions.clear()
        for session in sessions:
            async with session.lock:
                self._invalidate_observation(session, state="closed")
                try:
                    await session.context.close()
                except Exception:
                    pass
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None

    async def _ensure_browser(self) -> Any:
        if self._browser is not None:
            return self._browser
        from playwright.async_api import async_playwright

        self._playwright = await async_playwright().start()
        launch_args = {"headless": bool(self.config.get("browser_headless", False))}
        if self.config.get("browser_executable_path"):
            launch_args["executable_path"] = str(self.config["browser_executable_path"])
        channel = self.config.get("browser_channel", "chrome")
        try:
            self._browser = await self._playwright.chromium.launch(channel=channel, **launch_args)
        except Exception:
            self._browser = await self._playwright.chromium.launch(**launch_args)
        return self._browser

    async def _install_request_policy(self, session: BrowserSession) -> None:
        async def route_handler(route: Any) -> None:
            url = route.request.url
            allowed, reason = _request_allowed(
                url,
                route.request.method,
                session.local_origins,
                session.allowed_domains,
            )
            if allowed:
                await route.continue_()
            else:
                await route.abort()

        await session.context.route("**/*", route_handler)
        await session.context.add_init_script(
            """
            (() => {
              if (!window.__ksDomVersionInstalled) {
                window.__ksDomVersionInstalled = true;
                window.__ksDomVersion = 0;
                const bump = () => { window.__ksDomVersion = (window.__ksDomVersion || 0) + 1; };
                new MutationObserver(records => {
                  if (records.some(r => r.type !== 'attributes' ||
                      r.attributeName !== 'data-ks-target-id')) bump();
                }).observe(document, {
                  childList: true, subtree: true, attributes: true, characterData: true
                });
                const BlockedWebSocket = class {
                  constructor() { throw new Error('WebSocket blocked by KnowSource browser policy'); }
                };
                Object.defineProperty(window, 'WebSocket', { value: BlockedWebSocket, configurable: false });
              }
            })();
            """
        )
        if hasattr(session.context, "route_web_socket"):
            async def websocket_handler(ws_route: Any) -> None:
                await ws_route.close()

            await session.context.route_web_socket("**/*", websocket_handler)

    async def _install_page_handlers(self, session: BrowserSession, page: Any) -> None:
        def invalidate(*_: Any) -> None:
            session.page_version += 1
            self._invalidate_observation(session, state="needs_observe")

        page.on("framenavigated", invalidate)
        page.on("domcontentloaded", invalidate)
        page.on("close", lambda *_: self._invalidate_observation(session, state="closed"))

        async def close_popup(popup: Any) -> None:
            invalidate()
            try:
                await popup.close()
            except Exception:
                pass

        page.on("popup", lambda popup: asyncio.create_task(close_popup(popup)))

    async def _observe(self, session: BrowserSession, context: dict[str, Any]) -> dict[str, Any]:
        session.state = "agent_control"
        session.current_origin = _origin(session.page.url)
        observed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        # Playwright temporarily inserts/removes screenshot styles, which bump
        # the DOM observer. Capture pixels before issuing an action observation.
        screenshot = await session.page.screenshot(full_page=True)
        targets = await self._read_targets(session, assign_attrs=True)
        session.observation_version += 1
        session.observed_page_version = session.page_version
        session.observed_dom_version = await self._dom_version(session)
        session.observation_id = f"obs_{session.observation_version}_{uuid.uuid4().hex}"
        session.targets = targets
        store = get_artifact_store(context, self.config)
        artifact = store.put_bytes(
            screenshot,
            kind="browser_screenshot",
            filename=f"{session.session_id}_{session.observation_id}.png",
            metadata={"url": session.page.url, "observation_id": session.observation_id},
        )
        output = {
            "session_id": session.session_id,
            "state": session.state,
            "observation_id": session.observation_id,
            "url": session.page.url,
            "title": await session.page.title(),
            "targets": targets,
            "screenshot_artifact_id": artifact["artifact_id"],
            "observed_at": observed_at,
        }
        return {"output": output, "artifact_ids": [artifact["artifact_id"]]}

    def _policy(self, allowed_domains: list[str], context: dict[str, Any]) -> dict[str, set[str]]:
        local_origins = set(self.config.get("browser_local_origins", []))
        base_url = context.get("browser_base_url") or self.config.get("browser_base_url")
        if base_url:
            local_origins.add(_origin(base_url))
        server_domains = {
            domain.lower().strip()
            for domain in self.config.get("browser_allowed_domains", [])
            if domain.strip()
        }
        requested_domains = {domain.lower().strip() for domain in allowed_domains if domain.strip()}
        if "*" in server_domains:
            external_domains = requested_domains or set()
        elif requested_domains:
            external_domains = {
                domain
                for domain in requested_domains
                if any(domain == allowed or domain.endswith("." + allowed) for allowed in server_domains)
            }
        else:
            external_domains = set(server_domains)
        return {"local_origins": local_origins, "external_domains": external_domains}

    def _session_guard(self, session: BrowserSession | None, *, require_agent: bool) -> ToolResult | None:
        if session is None:
            return ToolResult.failed("BROWSER_SESSION_NOT_FOUND", "Browser session not found.", retryable=False)
        if session.state == "closed":
            return ToolResult.failed("BROWSER_SESSION_CLOSED", "Browser session is closed.", retryable=False)
        if session.state == "manual_control":
            return ToolResult.blocked("MANUAL_CONTROL", "Browser is under manual control; continue_session then observe.", retryable=True)
        return None

    def _run_guard(self, session: BrowserSession, context: dict[str, Any]) -> ToolResult | None:
        context_run_id = context.get("run_id")
        if session.run_id and context_run_id and session.run_id != context_run_id:
            return ToolResult.blocked(
                "BROWSER_RUN_MISMATCH",
                "Browser session belongs to a different run_id.",
                retryable=False,
            )
        return None

    async def _action_allowed(self, session_id: str, observation_id: str, context: dict[str, Any]) -> ToolResult | None:
        session = self._sessions.get(session_id)
        guard = self._session_guard(session, require_agent=True)
        if guard is not None:
            return guard
        assert session is not None
        run_guard = self._run_guard(session, context)
        if run_guard is not None:
            return run_guard
        if observation_id != session.observation_id:
            return ToolResult.blocked("STALE_OBSERVATION", "Action target must come from the current observation.", retryable=True)
        if session.observed_page_version != session.page_version:
            self._invalidate_observation(session, state="needs_observe")
            return ToolResult.blocked("STALE_OBSERVATION", "Page changed after observation; observe again.", retryable=True)
        current_dom_version = await self._dom_version(session)
        if current_dom_version != session.observed_dom_version:
            self._invalidate_observation(session, state="needs_observe")
            return ToolResult.blocked("STALE_OBSERVATION", "DOM changed after observation; observe again.", retryable=True)
        current_origin = _origin(session.page.url)
        if current_origin not in session.local_origins:
            return ToolResult.blocked("READ_ONLY_EXTERNAL", "External browser sessions are read-only.", retryable=False)
        if not context.get("approved", False):
            return ToolResult.blocked("APPROVAL_REQUIRED", "Browser write actions require approved=True.", retryable=True)
        return None

    async def _resolve_target(self, session: BrowserSession, requested: BrowserTarget) -> dict[str, Any] | ToolResult:
        fresh_targets = await self._read_targets(session, assign_attrs=False)
        candidates = fresh_targets
        if requested.target_id:
            candidates = [target for target in candidates if target["target_id"] == requested.target_id]
        else:
            if requested.role is not None:
                candidates = [target for target in candidates if target.get("role") == requested.role]
            if requested.name is not None:
                candidates = [target for target in candidates if target.get("name") == requested.name]
            if requested.record is not None:
                candidates = [target for target in candidates if target.get("record") == requested.record]
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            return ToolResult.blocked("TARGET_NOT_FOUND", "No target matched role/name/record from current observation.", retryable=True)
        return ToolResult.blocked(
            "TARGET_AMBIGUOUS",
            "Target matched more than one element; provide role, name, and record or target_id.",
            retryable=True,
            details={"matches": candidates[:10]},
        )

    async def _read_targets(self, session: BrowserSession, *, assign_attrs: bool) -> list[dict[str, Any]]:
        raw_targets = await session.page.evaluate(
            """
            (assignAttrs) => {
              const selector = 'a,button,input,textarea,select,[role],[data-record-id],[data-testid]';
              const labelFor = (el) => {
                if (el.id) {
                  const direct = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
                  if (direct) return direct.innerText || direct.textContent || '';
                }
                const wrapped = el.closest('label');
                return wrapped ? (wrapped.innerText || wrapped.textContent || '') : '';
              };
              const nodes = Array.from(document.querySelectorAll(selector)).filter(el => {
                const r = el.getBoundingClientRect();
                const style = window.getComputedStyle(el);
                return r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
              }).slice(0, 200);
              const rows = nodes.map((el, index) => {
                const explicitRole = el.getAttribute('role');
                const role = explicitRole || (
                  el.tagName === 'A' ? 'link' :
                  el.tagName === 'BUTTON' || el.type === 'submit' ? 'button' :
                  ['INPUT','TEXTAREA','SELECT'].includes(el.tagName) ? 'input' : 'generic'
                );
                const label = (labelFor(el) || '').trim().replace(/\\s+/g, ' ').slice(0, 160);
                const accessibleName = el.getAttribute('aria-label') || label ||
                  el.getAttribute('name') || el.getAttribute('placeholder') ||
                  el.innerText || el.value || el.textContent || '';
                const record = el.getAttribute('data-record-id') || el.getAttribute('data-testid') || '';
                return {index, role, name: accessibleName.trim().replace(/\\s+/g, ' ').slice(0, 160),
                        label, tag: el.tagName.toLowerCase(), record};
              });
              for (const row of rows) {
                const seed = `${row.index}|${row.role}|${row.name}|${row.tag}|${row.record}`;
                let hash = 0;
                for (let i = 0; i < seed.length; i++) {
                  hash = ((hash << 5) - hash + seed.charCodeAt(i)) | 0;
                }
                row.target_id = `t_${row.index}_${Math.abs(hash).toString(16)}`;
                row.selector = `[data-ks-target-id="${row.target_id}"]`;
                if (assignAttrs && nodes[row.index]) {
                  nodes[row.index].setAttribute('data-ks-target-id', row.target_id);
                }
              }
              return rows;
            }
            """,
            assign_attrs,
        )
        targets = []
        for raw in raw_targets:
            if "target_id" not in raw:
                seed = f"{raw.get('index')}|{raw.get('role')}|{raw.get('name')}|{raw.get('tag')}|{raw.get('record')}"
                raw["target_id"] = "t_" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
                raw["selector"] = f"[data-ks-target-id='{raw['target_id']}']"
            targets.append(raw)
        return targets

    async def _dom_version(self, session: BrowserSession) -> int:
        try:
            value = await session.page.evaluate("() => window.__ksDomVersion || 0")
            return int(value)
        except Exception:
            return -1

    def _invalidate_observation(
        self,
        session: BrowserSession,
        *,
        state: Literal["agent_control", "manual_control", "needs_observe", "closed"] | None = None,
    ) -> None:
        session.observation_id = None
        session.targets = []
        if state is not None:
            session.state = state


def _origin(url: str) -> str:
    parsed = urlparse(url)
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{parsed.hostname}{port}" if parsed.scheme and parsed.hostname else ""


def _url_allowed(url: str, local_origins: set[str], external_domains: set[str]) -> tuple[bool, str]:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, "Only http(s) browser URLs are allowed."
    origin = _origin(url)
    if origin in local_origins:
        return True, ""
    host = parsed.hostname or ""
    if _is_private_host(host):
        return False, "Private/local hosts are blocked unless configured as the local demo origin."
    if not external_domains:
        return False, "External browser access requires an explicit allowed domain."
    if any(host == domain or host.endswith("." + domain) for domain in external_domains):
        return True, ""
    return False, f"Host {host!r} is not in the browser whitelist."


def _request_allowed(
    url: str,
    method: str,
    local_origins: set[str],
    external_domains: set[str],
) -> tuple[bool, str]:
    allowed, reason = _url_allowed(url, local_origins, external_domains)
    if not allowed:
        return allowed, reason
    if _origin(url) in local_origins:
        return True, ""
    if method.upper() not in {"GET", "HEAD"}:
        return False, "External browser requests are read-only; non-GET/HEAD was blocked."
    return True, ""


def _is_private_host(host: str) -> bool:
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local


def _session_public(session: BrowserSession) -> dict[str, Any]:
    return {
        "session_id": session.session_id,
        "state": session.state,
        "url": getattr(session.page, "url", None),
        "observation_id": session.observation_id,
        "target_count": len(session.targets),
    }


def _browser_dependency_error(exc: Exception) -> bool:
    message = str(exc).lower()
    needles = (
        "executable doesn't exist",
        "chrome",
        "chromium",
        "playwright install",
        "browserType.launch",
        "failed to launch",
    )
    return any(needle.lower() in message for needle in needles)
