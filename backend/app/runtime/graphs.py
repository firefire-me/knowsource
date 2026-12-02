"""KnowSource 运行时真实 LangGraph 图装配。

本模块只在依赖存在时构建 StateGraph；checkpoint 由调用方传入实际
AsyncSqliteSaver。业务账本仍由 RuntimeManager/Repository 负责，图只保存可恢复的
控制状态，避免把工具回执和审批复制成第二份事实来源。
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class RuntimeGraphState(TypedDict, total=False):
    run_id: str
    preset: str
    phase: str
    next_step_id: str | None
    done: bool
    failed: bool
    error: dict[str, Any] | None
    loop_count: int
    agent_id: str | None
    allowed_tools: list[str]
    private_evidence_ids: list[str]
    decision_summary: str


@dataclass(frozen=True)
class GraphRuntimeInfo:
    available: bool
    reason: str = ""
    checkpointer_type: str | None = None
    checkpoint_db: str | None = None


def langgraph_available() -> bool:
    try:
        return importlib.util.find_spec("langgraph.graph") is not None
    except ModuleNotFoundError:
        return False


def sqlite_checkpointer_available() -> bool:
    try:
        return importlib.util.find_spec("langgraph.checkpoint.sqlite.aio") is not None
    except ModuleNotFoundError:
        return False


def runtime_info(checkpointer: Any | None = None, checkpoint_db: str | None = None) -> GraphRuntimeInfo:
    if not langgraph_available():
        return GraphRuntimeInfo(False, "langgraph is not installed", None, checkpoint_db)
    if checkpointer is None:
        return GraphRuntimeInfo(True, "langgraph installed; saver not opened yet", None, checkpoint_db)
    return GraphRuntimeInfo(True, "langgraph installed with SQLite saver", type(checkpointer).__name__, checkpoint_db)


def graph_config(run: dict[str, Any], namespace: str = "main") -> dict[str, Any]:
    return {
        "configurable": {
            "thread_id": str(run["thread_id"]),
            "checkpoint_ns": "",
        }
    }


def child_graph_config(run: dict[str, Any], agent_id: str) -> dict[str, Any]:
    return {
        "configurable": {
            "thread_id": f"{run['thread_id']}:{agent_id}",
            "checkpoint_ns": "",
            "agent_id": agent_id,
        }
    }


def build_runtime_graph(manager: Any, checkpointer: Any) -> Any:
    """构建主运行图：planning -> deciding -> tool -> synthesize。"""

    builder = StateGraph(RuntimeGraphState)
    builder.add_node("planning", manager.graph_planning_node)
    builder.add_node("deciding", manager.graph_deciding_node)
    builder.add_node("tool", manager.graph_tool_node)
    builder.add_node("synthesize", manager.graph_synthesize_node)
    builder.add_edge(START, "planning")
    builder.add_edge("planning", "deciding")
    builder.add_conditional_edges("deciding", _route_after_decision, {"tool": "tool", "synthesize": "synthesize"})
    builder.add_edge("tool", "deciding")
    builder.add_edge("synthesize", END)
    return builder.compile(checkpointer=checkpointer)


def build_child_agent_graph(manager: Any, checkpointer: Any) -> Any:
    """构建多 Agent 子图：每个子图私有 thread/namespace 和证据范围。"""

    builder = StateGraph(RuntimeGraphState)
    builder.add_node("child_decide", manager.child_decide_node)
    builder.add_node("child_tool", manager.child_tool_node)
    builder.add_node("child_finish", manager.child_finish_node)
    builder.add_edge(START, "child_decide")
    builder.add_conditional_edges("child_decide", _route_after_child_decision, {"tool": "child_tool", "finish": "child_finish"})
    builder.add_edge("child_tool", "child_decide")
    builder.add_edge("child_finish", END)
    return builder.compile(checkpointer=checkpointer)


def _route_after_decision(state: RuntimeGraphState) -> Literal["tool", "synthesize"]:
    return "synthesize" if state.get("done") else "tool"


def _route_after_child_decision(state: RuntimeGraphState) -> Literal["tool", "finish"]:
    return "finish" if state.get("done") else "tool"
