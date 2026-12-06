"""multi-agent handoff 工具：把 subagent 子图封装为 LangChain 标准工具。

agent-as-tool 写法：supervisor 不直接持有或调用子图，而是像选择普通工具一样，
按工具的 name / description / JSON input schema 产出结构化 tool call；
工具执行体内部驱动编译好的 subagent 子图并返回结构化结果。

- 离线规则主管与在线 LLM 主管产出同构的 ``{"name", "args"}`` 调用，
  LLM function-calling 可直接使用 ``tool_call_schema``；
- 工具只负责自身生命周期（事件、子图调用、checkpoint 归档），
  计划、证据与审批的事实来源仍在 Repository，不在工具间复制第二份状态。
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


class SubagentTaskInput(BaseModel):
    """handoff 工具入参：主管给子 Agent 的独立取证任务。"""

    task: str = Field(
        description="指派给该子 Agent 的独立取证任务，只允许包含其工具白名单可回答的范围"
    )


# subagent 工具注册表：身份、主图节点名、工具白名单与给主管看的 handoff 描述。
# 新增一个子 Agent 只需在此登记一项并由图装配挂载同名节点。
SUBAGENT_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "agent_id": "local_agent",
        "tool_name": "local_agent",
        "node": "local_agent",
        "allowed_tools": ["local_search"],
        "description": (
            "本地制度取证子 Agent。仅可调用 local_search 检索企业内部制度，"
            "负责公司政策、报销标准、审批边界等内部事实；不访问外部网络。"
        ),
    },
    {
        "agent_id": "web_agent",
        "tool_name": "web_agent",
        "node": "web_agent",
        "allowed_tools": ["web_search"],
        "description": (
            "外部公开信息取证子 Agent。仅可调用 web_search 在白名单域名内检索，"
            "负责外部公开事实与冻结网络观察；不得引用公司内部制度。"
        ),
    },
)


def build_subagent_tools(manager: Any) -> dict[str, StructuredTool]:
    """按注册表构建 handoff 工具，工具 coroutine 委托给 manager 统一执行入口。"""

    tools: dict[str, StructuredTool] = {}
    for spec in SUBAGENT_REGISTRY:

        async def _execute(task: str, config: RunnableConfig, _spec: dict[str, Any] = spec) -> str:
            outcome = await manager.invoke_subagent(
                agent_id=_spec["agent_id"],
                allowed_tools=list(_spec["allowed_tools"]),
                task=task,
                config=config,
            )
            return json.dumps(outcome, ensure_ascii=False)

        tools[spec["tool_name"]] = StructuredTool.from_function(
            coroutine=_execute,
            name=spec["tool_name"],
            description=spec["description"],
            args_schema=SubagentTaskInput,
        )
    return tools
