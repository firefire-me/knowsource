"""KnowSource runtime 预置场景目录。

场景只包含输入、能力配置和演示提示，不包含 eval expected_locations/key_points，
避免运行时读取验收答案。
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

SCENARIOS: list[dict[str, Any]] = [
    {
        "scenario_id": "workflow-policy-basic",
        "title": "传统 RAG：制度引用问答",
        "goal": "根据本地制度回答差旅住宿与交通报销条件，并列出引用。",
        "preset": "workflow",
        "planner_mode": "demo",
        "source_mode": "replay",
        "tags": ["workflow", "local"],
    },
    {
        "scenario_id": "local-vpn-gap",
        "title": "本地证据缺口：VPN/远程办公说明",
        "goal": "核对制度中是否有 VPN 或远程办公差旅例外；如本地证据不足，明确缺口。",
        "preset": "react",
        "planner_mode": "demo",
        "source_mode": "replay",
        "tags": ["react", "gap"],
    },
    {
        "scenario_id": "web-supplement-transport",
        "title": "网络补搜：冻结交通观察",
        "goal": "结合公司差旅制度和虚构冻结观察，核对杭州机场到市区交通方式，保留实时信息缺口。",
        "preset": "react",
        "planner_mode": "demo",
        "source_mode": "replay",
        "tags": ["web", "replay"],
    },
    {
        "scenario_id": "deepsearch-city-transport",
        "title": "Deep Search：拆题补证",
        "goal": "拆解杭州机场交通方式、交通票价与适用日期、公司报销政策优先级，用虚构冻结观察输出带缺口的研究摘要。",
        "preset": "plan_execute",
        "planner_mode": "demo",
        "source_mode": "replay",
        "tags": ["deepsearch", "plan"],
    },
    {
        "scenario_id": "multi-agent-conflict",
        "title": "多 Agent：本地与网络证据冲突保留",
        "goal": "让本地制度 Agent 和网络取证 Agent 独立核对短途优先高铁二等座与冻结跨城出租车推荐，保留冲突和口径差异。",
        "preset": "multi_agent",
        "planner_mode": "demo",
        "source_mode": "replay",
        "tags": ["multi_agent", "conflict"],
    },
    {
        "scenario_id": "budget-exhausted",
        "title": "预算耗尽：停止继续补搜",
        "goal": "在极小工具预算下尝试完成差旅研究，预算耗尽后停止并保留已取得证据。",
        "preset": "react",
        "planner_mode": "demo",
        "source_mode": "replay",
        "budget": {"max_tool_calls": 1, "max_search_rounds": 1},
        "tags": ["budget"],
    },
    {
        "scenario_id": "duplicate-create",
        "title": "重复创建：request_key 幂等",
        "goal": "重复提交同一 request_key 时复用原 run，不重复调度。",
        "preset": "workflow",
        "planner_mode": "demo",
        "source_mode": "replay",
        "tags": ["idempotency"],
    },
    {
        "scenario_id": "checkpoint-recovery",
        "title": "Checkpoint 恢复：重启后续跑",
        "goal": "演示已完成工具调用凭据复用，恢复时不重复执行成功调用。",
        "preset": "plan_execute",
        "planner_mode": "demo",
        "source_mode": "replay",
        "tags": ["checkpoint", "recovery"],
    },
    {
        "scenario_id": "python-approval-approve",
        "title": "Python 计算审批：批准执行",
        "goal": "审批后执行隔离 Python 计算行程 CSV，可用时导出计算 Artifact。",
        "preset": "plan_execute",
        "planner_mode": "demo",
        "source_mode": "replay",
        "tags": ["python", "approval"],
    },
    {
        "scenario_id": "python-approval-reject",
        "title": "Python 计算审批：拒绝停止",
        "goal": "拒绝 Python 代码执行审批，任务保留报告草稿并停止副作用。",
        "preset": "plan_execute",
        "planner_mode": "demo",
        "source_mode": "replay",
        "tags": ["python", "reject"],
    },
    {
        "scenario_id": "python-approval-edit",
        "title": "Python 计算审批：修改参数重审",
        "goal": "修改待执行代码或输入 Artifact 后形成新计划版本，旧审批失效。",
        "preset": "plan_execute",
        "planner_mode": "demo",
        "source_mode": "replay",
        "tags": ["python", "edit"],
    },
    {
        "scenario_id": "browser-expense-submit",
        "title": "本地浏览器填表：差旅申请",
        "goal": "读取虚构行程 CSV，审批后计算合规交通金额，用浏览器填写本地差旅申请，提交后回读申请编号。",
        "preset": "plan_execute",
        "planner_mode": "demo",
        "source_mode": "replay",
        "budget": {"max_model_steps": 32},
        "tags": ["browser", "expense"],
    },
    {
        "scenario_id": "unknown-effect-reconcile",
        "title": "未知副作用：回读核对",
        "goal": "模拟提交成功但回执丢失，进入 unknown_effect 并要求 reconcile 后才能续跑。",
        "preset": "plan_execute",
        "planner_mode": "demo",
        "source_mode": "replay",
        "budget": {"max_model_steps": 32},
        "tags": ["unknown_effect", "reconcile"],
    },
]


def get_scenario(scenario_id: str | None) -> dict[str, Any] | None:
    if not scenario_id:
        return None
    for scenario in SCENARIOS:
        if scenario["scenario_id"] == scenario_id:
            return deepcopy(scenario)
    return None


def capabilities_scenarios() -> list[dict[str, Any]]:
    return [
        {
            "scenario_id": item["scenario_id"],
            "title": item["title"],
            "goal": item["goal"],
            "preset": item["preset"],
            "planner_mode": item.get("planner_mode", "demo"),
            "source_mode": item.get("source_mode", "replay"),
            "tags": list(item.get("tags", [])),
        }
        for item in SCENARIOS
    ]
