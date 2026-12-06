"""知源 KnowSource 本地 HTTP API。

离线内核为默认链路，在线模型（bge-m3 向量 / 在线 chat 生成）为可选增强：
- POST /api/ask   单问，返回完整 RAGTrace（前端检索漏斗的数据源）
- GET  /api/eval  跑评测集，返回逐题闸门判定与汇总
- GET  /api/meta  语料、可选检索模式与当前引擎状态
"""
from __future__ import annotations

import json
import os
import platform
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from .llm.config import ChatConfig, LLMConfig, SiliconFlowConfig, load_llm_config, mask_key
from .pipeline.rag import KnowledgeBase, RAGPipeline
from .settings import EVAL_SET_PATH, PROJECT_ROOT, SETTINGS

def _offline() -> bool:
    return os.getenv("KNOWSOURCE_OFFLINE", "").lower() in {"1", "true", "yes"}


@lru_cache(maxsize=1)
def offline_pipeline() -> RAGPipeline:
    cfg = LLMConfig(SiliconFlowConfig(api_key=""), ChatConfig(api_key=""))
    return RAGPipeline(KnowledgeBase.build(llm_config=cfg), llm_config=cfg)


@asynccontextmanager
async def lifespan(application: FastAPI):
    from .demo.expense import ExpenseStore, create_expense_router
    from .experiments import ExperimentService
    from .runtime.artifacts import ArtifactStore
    from .runtime.manager import RuntimeManager
    from .runtime.repository import Repository
    from .runtime_http import create_runtime_router
    from .tools.gateway import ToolGateway

    cfg = (LLMConfig(SiliconFlowConfig(api_key=""), ChatConfig(api_key=""))
           if _offline() else load_llm_config())
    root = Path(os.getenv("KNOWSOURCE_RUNTIME_DIR", "data/runtime"))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    repository = Repository(root)
    artifacts = ArtifactStore(root / "artifacts", max_bytes=4 * 1024 * 1024)
    expense_store = ExpenseStore(root / "expenses.json")
    browser_url = os.getenv("KNOWSOURCE_BROWSER_BASE_URL", "http://127.0.0.1:8000")
    if platform.system() == "Windows":
        # Docker Desktop on Windows 通过 named pipe 暴露引擎。
        docker_host = os.getenv("DOCKER_HOST") or "npipe:////./pipe/docker_engine"
    else:
        colima_socket = Path.home() / ".colima/default/docker.sock"
        docker_host = os.getenv("DOCKER_HOST") or (
            f"unix://{colima_socket}" if colima_socket.exists() else "unix:///var/run/docker.sock")
    config = {
        "root_dir": root, "runtime_dir": root,
        "llm_config": cfg, "chat_config": cfg.chat,
        "llm_enabled": cfg.chat.enabled and not _offline(),
        "tavily_api_key": "" if _offline() else os.getenv("TAVILY_API_KEY", ""),
        "tavily_replay_path": str(PROJECT_ROOT / "fixtures/web/tavily_replay.json"),
        "expense_lookup": expense_store.lookup,
        "browser_base_url": browser_url,
        "browser_local_origins": [browser_url],
        "browser_allowed_domains": [v.strip() for v in os.getenv(
            "KNOWSOURCE_BROWSER_ALLOWED_DOMAINS", "docs.python.org,docs.langchain.com").split(",") if v.strip()],
        "browser_headless": os.getenv("KNOWSOURCE_BROWSER_HEADLESS", "false").lower() == "true",
        "docker_base_url": docker_host,
        "python_image": os.getenv("KNOWSOURCE_PYTHON_IMAGE", "knowsource-python:latest"),
        "python_timeout": float(os.getenv("KNOWSOURCE_PYTHON_TIMEOUT", "15")),
    }
    pipe = offline_pipeline()
    gateway = ToolGateway(pipe.kb, artifacts, config)
    manager = RuntimeManager(repository, pipe, gateway, artifacts, config=config)
    experiments = ExperimentService(root, manager, pipe)
    application.state.manager = manager
    application.state.repository = repository
    application.state.gateway = gateway
    application.state.experiments = experiments
    application.state.expense_store = expense_store
    application.router.routes[:] = list(BASE_ROUTES)
    application.include_router(create_runtime_router(manager, repository, artifacts, gateway, config))
    application.include_router(create_expense_router({"data_path": root / "expenses.json"},
                                                    store=expense_store))

    await manager.start()
    try:
        yield
    finally:
        await experiments.close()
        await manager.close()
        close = getattr(gateway.browser, "close", None)
        if close:
            await close()


app = FastAPI(title="KnowSource Agent Workbench", lifespan=lifespan)
# Vite dev server 跨端口访问，本地演示放开本机来源
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:5174",
        "http://localhost:5174",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

RETRIEVAL_MODES = ["hybrid", "bm25", "vector", "structure"]


@lru_cache(maxsize=1)
def pipeline() -> RAGPipeline:
    # 索引构建较重，全局只做一次，后续问答复用同一索引
    return offline_pipeline() if _offline() else RAGPipeline(KnowledgeBase.build())


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    mode: str = "hybrid"


@app.get("/api/health")
def health() -> dict:
    pipe = pipeline()
    return {"status": "ok", "offline": not pipe.llm_config.chat.enabled and not pipe.llm_config.siliconflow.enabled,
            "embedder_mode": pipe.kb.embedder_mode, "generator_mode": pipe.generator_mode}


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    mode = req.mode if req.mode in RETRIEVAL_MODES else "hybrid"
    question = req.question.strip()
    if not question:
        return {"error": "问题不能为空"}
    return pipeline().answer(question, retrieval_mode=mode).to_dict()


@app.get("/api/eval")
def eval_suite() -> dict:
    cases = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))["cases"]
    rows = []
    correct = 0
    hallucination_pass = 0   # 该拒答却答了
    over_conservative = 0    # 有据却拒答

    for case in cases:
        trace = pipeline().answer(case["question"]).to_dict()
        gate_ok = case["should_answer"] == (not trace["rejected"])
        correct += int(gate_ok)
        if not gate_ok:
            if case["should_answer"] and trace["rejected"]:
                over_conservative += 1
            else:
                hallucination_pass += 1
        rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "category": case["category"],
                "should_answer": case["should_answer"],
                "rejected": trace["rejected"],
                "top_score": trace["top_score"],
                "guardrail_reason": trace["guardrail_reason"],
                "correct": gate_ok,
            }
        )

    total = len(cases)
    return {
        "threshold": SETTINGS.guardrail.reject_threshold,
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4),
        "hallucination_pass": hallucination_pass,
        "over_conservative": over_conservative,
        "rows": rows,
    }


@app.get("/api/meta")
def meta() -> dict:
    pipe = pipeline()
    kb = pipe.kb
    cfg = pipe.llm_config
    return {
        "modes": RETRIEVAL_MODES,
        "threshold": SETTINGS.guardrail.reject_threshold,
        "documents": [
            {"doc_id": doc.doc_id, "title": doc.title} for doc in kb.documents
        ],
        "parent_count": len(kb.parents),
        "child_count": len(kb.children),
        "engine": {
            "embedder_mode": kb.embedder_mode,
            "generator_mode": pipe.generator_mode,
            "siliconflow": {
                "enabled": cfg.siliconflow.enabled,
                "model": cfg.siliconflow.model,
                "key_masked": mask_key(cfg.siliconflow.api_key),
            },
            "chat": {
                "enabled": cfg.chat.enabled,
                "provider": cfg.chat.provider,
                "model": cfg.chat.model,
                "key_masked": mask_key(cfg.chat.api_key),
            },
        },
    }


from .runtime.models import RuntimeStoreError


@app.exception_handler(RuntimeStoreError)
async def runtime_error_handler(_request, exc: RuntimeStoreError):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.to_dict()})


@app.get("/api/experiments")
def experiment_latest():
    return app.state.experiments.get()


@app.post("/api/experiments", status_code=202)
async def experiment_start():
    return await app.state.experiments.start()


@app.get("/api/experiments/{experiment_id}")
def experiment_get(experiment_id: str):
    return app.state.experiments.get(experiment_id)

@app.get("/api/experiments/{experiment_id}/export")
def experiment_export(experiment_id: str):
    report = app.state.experiments.get(experiment_id)
    if report.get("status") in {"missing", "empty"}:
        raise HTTPException(404, "实验不存在")
    return Response(json.dumps(report, ensure_ascii=False, indent=2), media_type="application/json",
                    headers={"Content-Disposition": 'attachment; filename="knowsource-experiment.json"'})


DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
if (DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST_DIR / "assets"), name="assets")


def frontend_page():
    index = DIST_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(503, "请先在 frontend 目录运行 npm run build，或访问 Vite 开发端口")
    return FileResponse(index)


for route in ("/", "/tasks", "/knowledge", "/tools", "/experiments", "/demo/expense"):
    app.add_api_route(route, frontend_page, methods=["GET"], include_in_schema=False)
app.add_api_route("/runs/{run_id}", frontend_page, methods=["GET"], include_in_schema=False)
BASE_ROUTES = tuple(app.router.routes)
