"""Server-owned demo inputs; neither prices nor evaluator answers come from an LLM."""
from pathlib import Path
from typing import Any

from ..settings import PROJECT_ROOT

TRIP_CODE = """import csv, json
from pathlib import Path
rows = list(csv.DictReader(Path('/input/trip_options.csv').open(encoding='utf-8')))
# The local policy prioritizes high speed rail second class for this short trip.
eligible = [r for r in rows if r['transport'] == 'high_speed_rail']
if not eligible:
    raise ValueError('No policy-compliant rail option in the supplied CSV')
selected = min(eligible, key=lambda r: int(r['amount_fen']))
result = {'city': selected['city'], 'transport': selected['transport'],
          'amount_fen': int(selected['amount_fen']),
          'amount_yuan': format(int(selected['amount_fen']) / 100, '.2f'),
          'option': selected['option'], 'source': 'trip_options.csv',
          'notice': 'Fictional trip data for demonstration; not a live fare'}
Path('/output/result.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False))
"""


def prepare_demo_request(request: dict[str, Any], artifacts: Any) -> dict[str, Any]:
    """Build a reproducible plan only for selected, explicitly labelled demos."""
    data = dict(request)
    if data.get("planner_mode", "demo") != "demo":
        return data
    scenario = data.get("scenario_id") or ""
    if not (scenario.startswith("python-approval-") or scenario in {
        "browser-expense-submit", "unknown-effect-reconcile",
    }):
        return data
    csv_path = PROJECT_ROOT / "data/datasets/trip_options.csv"
    source = artifacts.put_bytes(csv_path.read_bytes(), "csv", "trip_options.csv",
                                 metadata={"fictional": True, "purpose": "trip-demo"})
    steps = [
        {"id": "trip_policy", "tool": "local_search",
         "args": {"question": "短途城际出差优先高铁二等座，出差申请需注明预计费用", "mode": "hybrid"},
         "summary": "读取本地差旅制度，核对候选交通方式", "status": "pending"},
        {"id": "trip_calculation", "tool": "python_execute",
         "args": {"code": TRIP_CODE, "input_artifact_ids": [source["artifact_id"]]},
         "depends_on": ["trip_policy"], "effect_type": "requires_approval",
         "summary": "审批后从虚构行程 CSV 选择合规方案并导出计算结果", "status": "pending"},
    ]
    if scenario in {"browser-expense-submit", "unknown-effect-reconcile"}:
        steps.append({
            "id": "expense_open", "tool": "browser_open",
            "args": {"url": "/demo/expense"}, "depends_on": ["trip_calculation"],
            "summary": "打开本地差旅申请页并观察控件", "status": "pending",
        })
        previous = "expense_open"
        for field, label, value in (
            ("project", "项目", "KnowSource行程演示"),
            ("city", "城市", "杭州"),
            ("amount", "金额（元）", "$calculation_amount_yuan"),
            ("reason", "事由", "根据本地制度选择高铁二等座；金额来自虚构行程 CSV"),
            ("submission", "申请识别码", "$submission_key"),
        ):
            observe = f"expense_observe_{field}"
            steps.append({
                "id": observe, "tool": "browser_observe",
                "args": {"session_id": "$latest_browser"}, "depends_on": [previous],
                "summary": f"填写{label}前重新观察页面", "status": "pending",
            })
            previous = f"expense_fill_{field}"
            steps.append({
                "id": previous, "tool": "browser_fill",
                "args": {"session_id": "$latest_browser", "observation_id": "$observation",
                         "target": {"role": "input", "name": label}, "value": value},
                "depends_on": [observe], "effect_type": "requires_approval",
                "summary": f"批准填写{label}", "status": "pending",
            })
        steps.extend([
            {"id": "expense_observe_submit", "tool": "browser_observe",
             "args": {"session_id": "$latest_browser"}, "depends_on": [previous],
             "summary": "重新核对提交目标", "status": "pending"},
            {"id": "expense_submit", "tool": "browser_click",
             "args": {"session_id": "$latest_browser", "observation_id": "$observation",
                      "target": {"role": "button", "name": "提交申请"}},
             "depends_on": ["expense_observe_submit"], "effect_type": "requires_approval",
             "summary": "批准提交虚构申请，使用任务识别码避免重复创建", "status": "pending"},
            {"id": "expense_receipt", "tool": "browser_extract",
             "args": {"session_id": "$latest_browser"},
             "depends_on": ["expense_submit"], "summary": "回读申请编号和计算金额", "status": "pending"},
        ])
    data["plan"] = steps
    return data
