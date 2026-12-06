# 运行时数据沉淀与崩溃恢复流程

> 三张图：① 正常执行时数据如何沉淀；② 崩溃后如何靠两个库接力恢复；③ `run_id` 与 `thread_id` 的分工关系。
> Mermaid 源码可直接在支持 Mermaid 的 Markdown 查看器中渲染；离线浏览打开同目录 `runtime-recovery-flow.html`。

## 图一：正常执行 —— 内存动作一路沉淀到两个硬盘库

```mermaid
flowchart TB
    API["POST /api/runs 建单<br/>（前端 / API）"]

    subgraph MEM["内存 worker 进程（崩溃即清空）"]
        RUN["worker 抢租约后执行图节点<br/>retrieve → calc → …"]
    end

    subgraph BIZ["app.db 业务库（JSON 文本，可审计）"]
        TR["runs：一行档案<br/>run_id ＋ thread_id / status / version / 租约"]
        TC["tool_calls：call_key 贴纸<br/>＋ arguments_hash / result_json"]
        AP["approvals：input_hash 审批单<br/>（interrupt 时生成）"]
        EV["events：只追加事件流水"]
        CR["checkpoint_refs：检查点台账"]
    end

    subgraph LG["langgraph.db 框架库（msgpack 二进制）"]
        CP["checkpoints：节点快照链"]
        WR["writes：状态通道内容块"]
    end

    API -->|"① INSERT 一行，同时生成 run_id / thread_id" | TR
    TR -->|"② 按 run_id 抢租约 lease"| RUN
    RUN -->|"③ 每次工具调用写入贴纸"| TC
    RUN -->|"全程追加事件"| EV
    RUN -->|"需要人工时 interrupt"| AP
    RUN -->|"④ 节点交卷，按 thread_id 自动存档"| CP
    CP --- WR
    RUN -->|"登记 checkpoint_id"| CR
    CR -. "引用" .-> CP
    RUN -. "心跳续租 / 状态变更 version+1" .-> TR

    classDef store fill:#eef6ff,stroke:#3b82f6,color:#0f172a
    classDef mem fill:#fff7ed,stroke:#f97316,color:#0f172a
    class TR,TC,AP,EV,CR,CP,WR store
    class RUN mem
```

## 图二：崩溃恢复 —— run_id 找案卷，thread_id 搬快照，哈希对账

```mermaid
flowchart TB
    BOOM(("💥 进程崩溃<br/>内存清空，硬盘不动"))
    NEW["新进程冷启动 worker（内存全新）"]
    SCAN["① 一条 SQL 扫描 runs：<br/>未结案 且 租约已过期 → 标记 interrupted"]
    RIDBOX["② 拿到 runs 行里的 run_id 与 thread_id"]
    SNAP["③ 按 thread_id 读 langgraph.db<br/>最新 checkpoint + writes，图状态原样复活"]
    MATCH["④ 逐步重算 call_key，回 tool_calls 对账"]
    DECIDE{"贴纸是否命中？"}
    REUSE["复用旧结果，记 tool_reused<br/>工具不重复执行（如 retrieve）"]
    EXEC["未命中：先核对 approvals 审批指纹<br/>通过后才真正执行（如容器 Python，仅一次）"]
    DONE["⑤ UPDATE runs：status=completed<br/>清空 lease_owner / lease_expires_at"]

    BOOM -->|"进程重启"| NEW
    NEW --> SCAN
    SCAN --> RIDBOX
    RIDBOX --> SNAP
    SNAP --> MATCH
    MATCH --> DECIDE
    DECIDE -->|"命中"| REUSE
    DECIDE -->|"未命中"| EXEC
    REUSE --> DONE
    EXEC --> DONE

    classDef boom fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef mem fill:#fff7ed,stroke:#f97316,color:#0f172a
    classDef biz fill:#eef6ff,stroke:#3b82f6,color:#0f172a
    classDef done fill:#ecfdf5,stroke:#10b981,color:#064e3b
    class BOOM boom
    class NEW,SNAP,MATCH mem
    class SCAN,RIDBOX,REUSE,EXEC biz
    class DONE done
```

## 图三：run_id 与 thread_id 为什么是两个 ID

```mermaid
flowchart LR
    subgraph BIZ2["业务层（app.db，对外 API 契约）"]
        RID["run_id（run_ 前缀）<br/>一次执行的案卷号<br/>状态机 / 预算 / 租约 / 审批 / 事件<br/>REST: /api/runs/run_id"]
    end

    subgraph LG2["框架层（langgraph.db，LangGraph 配置键）"]
        TID["thread_id（thread_ 前缀）<br/>一条持久会话线<br/>检查点链 / interrupt 后续跑"]
        NS0["主图 checkpoint_ns = 空"]
        NS1["子图 checkpoint_ns = local_agent:uuid"]
    end

    RID -. "runs 行登记，当前严格 1:1" .-> TID
    TID --> NS0
    TID --> NS1
    NOTE["扩展位：1 条 thread 可承载 N 次 run<br/>（多轮追问 / 失败续跑），故两个 ID 不合并"]
    TID -.-> NOTE

    classDef biz fill:#eef6ff,stroke:#3b82f6,color:#0f172a
    classDef fw fill:#ecfdf5,stroke:#10b981,color:#0f172a
    classDef note fill:#fef9c3,stroke:#ca8a04,color:#713f12
    class RID biz
    class TID,NS0,NS1 fw
    class NOTE note
```

## 一句话记忆

- **写操作一路向硬盘沉淀**：业务事实进 `app.db`（人读得懂的 JSON），图状态进 `langgraph.db`（框架私有的 msgpack）；
- **崩溃只清空内存**：恢复时先用 `run_id` 捞到过期租约的案卷，再用案卷上的 `thread_id` 把检查点搬回内存；
- **靠哈希对账决定复用**：重算 `call_key` 命中历史贴纸就复用结果，参数改一个字哈希雪崩，必须重新执行、重新审批。
