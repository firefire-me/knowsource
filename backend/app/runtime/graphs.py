"""KnowSource 运行时 LangGraph 图装配。

采用 LangGraph 推荐的 supervisor + subgraph 写法：

- 主图是一张 supervisor 状态图：planning → supervisor(deciding) → tool/synthesize，
  multi-agent 模式下 supervisor 通过条件边原生扇出两个 subagent 节点，
  汇合到 agent_join barrier 后再回到 supervisor，替代节点内部手工 gather；
- 每个 subagent 是一张独立编译的子图（build_child_agent_graph），由薄包装节点
  在主图中显式调用。父子图共享同一个 thread_id，LangGraph 自动以节点名维护
  嵌套 checkpoint namespace（如 ``local_agent:<run-uuid>``）；
- 业务账本仍由 RuntimeManager/Repository 负责，图只保存可恢复的控制状态，
  避免把工具回执和审批复制成第二份事实来源。
"""
from __future__ import annotations

import importlib.util
import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from .agent_tools import SUBAGENT_REGISTRY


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
    # multi-agent agent-as-tool：supervisor 产出的 handoff tool_call 计划，
    # 以及两个 subagent 工具并行回写的执行结果（add reducer 汇合，避免同 step 并发更新冲突）。
    multi_agent_done: bool
    agent_tool_calls: list[dict[str, Any]]
    agent_outcomes: Annotated[list[dict[str, Any]], operator.add]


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


def build_runtime_graph(manager: Any, checkpointer: Any) -> Any:
    """构建 supervisor 主图。

    拓扑::

        START → planning → supervisor ──tool──► tool ──┐
                              │  ▲                      │
                              │  └──────────────────────┘
                              │
                              ├──(multi-agent 并行扇出)──► local_agent ──┐
                              │                          ► web_agent ──► agent_join ──► supervisor
                              │
                              └──done──► synthesize → END
    """
    builder = StateGraph(RuntimeGraphState)
    builder.add_node("planning", manager.graph_planning_node)
    builder.add_node("supervisor", manager.graph_deciding_node)
    builder.add_node("tool", manager.graph_tool_node)
    builder.add_node("synthesize", manager.graph_synthesize_node)

    # subagent handoff 工具节点：节点名即工具名，也是 LangGraph 自动分配的
    # 子命名空间前缀；节点内部通过工具注册表执行，而非直接调用子图。
    for spec in SUBAGENT_REGISTRY:
        builder.add_node(spec["node"], manager.make_subagent_node(spec))
    builder.add_node("agent_join", manager.graph_agent_join_node)

    builder.add_edge(START, "planning")
    builder.add_edge("planning", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        _route_after_supervisor,
        {
            "tool": "tool",
            "synthesize": "synthesize",
            "local_agent": "local_agent",
            "web_agent": "web_agent",
        },
    )
    builder.add_edge("tool", "supervisor")
    builder.add_edge("local_agent", "agent_join")
    builder.add_edge("web_agent", "agent_join")
    builder.add_edge("agent_join", "supervisor")
    builder.add_edge("synthesize", END)
    return builder.compile(checkpointer=checkpointer)


def build_child_agent_graph(manager: Any, checkpointer: Any) -> Any:
    """构建 subagent 子图：私有 state 通道、工具白名单与私有证据范围。

    同一份编译产物被主图的两个包装节点按各自 agent_id 分别调用，
    子图 checkpoint 由 LangGraph 按主图节点名自动隔离命名空间。
    """
    builder = StateGraph(RuntimeGraphState)
    builder.add_node("child_decide", manager.child_decide_node)
    builder.add_node("child_tool", manager.child_tool_node)
    builder.add_node("child_finish", manager.child_finish_node)
    builder.add_edge(START, "child_decide")
    builder.add_conditional_edges("child_decide", _route_after_child_decision, {"tool": "child_tool", "finish": "child_finish"})
    builder.add_edge("child_tool", "child_decide")
    builder.add_edge("child_finish", END)
    return builder.compile(checkpointer=checkpointer)


def _route_after_supervisor(state: RuntimeGraphState) -> Literal["tool", "synthesize"] | list[str]:
    """supervisor 路由：multi-agent 按 handoff 工具调用计划原生并行扇出。"""
    if state.get("phase") == "multi_agent_dispatch":
        return [spec["node"] for spec in SUBAGENT_REGISTRY]
    return "synthesize" if state.get("done") else "tool"


def _route_after_child_decision(state: RuntimeGraphState) -> Literal["tool", "finish"]:
    return "finish" if state.get("done") else "tool"
