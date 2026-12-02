# 知源 KnowSource

离线优先的企业知识库 Agent 工作台，保留原有 RAG 检索、忠实度断言和 18 题评测，并扩展任务轨迹、规则/模型规划、人工审批、代码计算与浏览器操作。全部公司制度、行程和申请数据为虚构演示数据。

默认走纯确定性内核（哈希向量 + 抽取式生成，无 LLM）。M4 起支持可选在线增强：配置一个硅基流动 Key 即可用 bge-m3 做知识页向量、在线 chat 模型做生成；**原 RAG 在 Key 缺失或在线调用失败时自动回退离线内核**。规则任务与冻结回放也无需模型；显式选择模型规划的任务会报告模型错误。

**项目状态：个人作品集原型，可本地运行，持续迭代。** 已包含 RAG、四种 Agent 控制流程、持久化运行记录及工具审批；下文 M2/M3/M4 沿用原 RAG 阶段名称。它用于展示设计与工程实践，当前仍有检索相关性和交互边界需要优化。

代码仓库：[firefire-me/knowsource](https://github.com/firefire-me/knowsource)。

## 快速开始

环境：Python 3.12、Node.js 20.19+ 或 22.12+；代码与浏览器任务另需 Docker 和 Chrome/Playwright Chromium。

```bash
# 1. 获取项目
git clone https://github.com/firefire-me/knowsource.git
cd knowsource

# 2. 创建虚拟环境并安装依赖
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 3. 构建前端
cd frontend
npm ci
npm run build
cd ..

# 4. 启动完整工作台，无需 Key
KNOWSOURCE_OFFLINE=true python -m uvicorn backend.app.api:app --host 127.0.0.1 --port 8000
```

打开 **http://127.0.0.1:8000/tasks**。先使用「规则规划 / 预置资料」，或进入「知识」页询问「一线城市住宿标准是多少」。任务详情显示问题、回答与执行过程；基础问答和规则任务无需 Docker 或浏览器安装。

在线模型是可选项：复制 `.env.example` 为 `.env`，填入 `SILICONFLOW_API_KEY` 后以 `KNOWSOURCE_OFFLINE=false` 重启。同一个 Key 支持向量和生成；实时网页检索另需 Tavily Key。详见下文「可选在线增强」。

另开终端并激活虚拟环境，可运行测试和命令行：

```bash
# 后端回归（在线层使用 mock，不发真实请求）
python -m unittest discover -s tests

# 单问演示，打印完整检索漏斗与引用溯源
python -m backend.app.cli ask "晚上加班到很晚才回家，打车的钱公司能报吗？"

# 检索/生成/闸门指标 + badcase 归因 + 阈值扫描
python -m backend.app.cli eval

# A/B 对照：bm25 相对 hybrid 的指标 diff 与逐题翻转
python -m backend.app.cli eval --mode hybrid --compare bm25
```

`ask` 支持 `--mode {hybrid,bm25,vector,structure}` 切换检索策略，便于对比单路与混合检索效果。

## 当前验证与限制

- 后端回归 140 项通过，前端 TypeScript 检查及生产构建通过；测试通过表示覆盖用例满足断言，不代表任意问题都能正确回答。
- 检索、要点覆盖与拒答指标基于 18 道固定演示题，不能外推为真实企业数据的准确率。阈值过滤已实现，但带有「查询」等泛词的问题仍可能误命中无关制度；中文语义相关性与时效性校验待加强。
- 规则规划和预置资料用于可复现演示。天气、实时价格等信息不在本地知识库内；当前系统仍可能出现弱相关答案，不能用它作为这些事实的可靠来源。
- Docker 代码执行、浏览器任务及实时模型需要各自依赖。模型超时、页面变化和恢复边界仍需继续验证；当前为单机原型，未实现真实企业多租户权限控制。
- 仓库仅包含代码、配置模板和虚构演示数据，本机密钥、运行账本、截图与调试日志不入库。可按上述命令自行生成运行记录。

## 离线评测体系（M2）

所有指标由确定性程序计算，不调用模型，同一输入永远同一结果。代码在 `backend/app/eval/`，命令行 `python -m backend.app.cli eval` 输出完整报告。

**三层指标：**

- **检索质量（parent 小节级，仅应答題）**：Hit@k、MRR、nDCG@k。ground truth 不用易变的 chunk_id，而用 `{doc, heading_contains}` 人类可读定位符，运行时对照实际切分解析，与切分策略解耦。
- **生成质量**：答案对 `key_points` 的子串覆盖率，衡量要点完整性。
- **闸门质量**：`should_answer × 实际拒答` 的混淆矩阵（TP/TN/FP/FN）与准确率、精确率、召回率、F1。

**badcase 四分类归因**（固定决策树，每题唯一责任环节）：

| 类别 | 含义 |
| --- | --- |
| `retrieval_miss` | 期望小节连三路召回并集都没进，问题在召回 |
| `rank_failure` | 召回到了但 rerank 后没进最终父块/被阈值拦下，问题在排序 |
| `generation_gap` | 检索与闸门正常，但答案没覆盖全 key_points，问题在生成 |
| `guardrail_error` | 拒答题被放行（幻觉），问题在闸门 |

**阈值扫描**：在 0.05~0.30 间逐点重算闸门判定，输出准确率/F1 权衡曲线并给出数据最优阈值，替代凭经验拍板。当前 18 用例下最优阈值恰好是 0.13（F1=1.0）；扫描显示降到 0.10 会出现 1 个幻觉放行、升到 0.20 会产生 3 个过度保守，量化佐证了当前取值。

**A/B 对照**：`--compare` 对两份报告输出逐指标 delta 与逐题判定/归因翻转，用于检索模式或切分参数的实验裁决。当前小语料下 hybrid/bm25/vector 的 parent 级指标被统一 rerank 抹平，structure 模式则出现可观测差异（Hit@1 升、Hit@3 降）。

评测跑出的一个真实发现：`vpn_troubleshoot` 被归为 `generation_gap`——期望小节已排第 2 召回，但抽取式生成按查询词覆盖度选句，漏掉了问题中未出现却属于答案的「证书/系统时间」要点，这正是 M4 接入 LLM 生成可改善的方向。

## 网页工作台（M3）

两个终端分别启动后端与前端，全程离线，浏览器访问 `http://127.0.0.1:5174/`：

```bash
# 终端 1：FastAPI（端口 8000，索引启动时构建一次并复用）
KNOWSOURCE_OFFLINE=true python -m uvicorn backend.app.api:app --host 127.0.0.1 --port 8000

# 终端 2：Vite 前端（端口 5174，/api 已代理到 8000）
cd frontend
npm install
npm run dev
```

前端使用 React 19 + TypeScript + Tailwind CSS 4 + shadcn/ui（Radix）。无需额外配置即可启动，保留原有深色绿色主题。

- `frontend/src/components/ui/`：按钮、输入、选择器、分组选择、卡片、表格与折叠等基础组件，操作按钮与单行控件默认高度为 44px。
- `Field`、`ActionBar`、`Panel`：统一字段标签、底边对齐的操作栏与页面区块；研究/工具页共用顶部布局，手机上选择器与按钮分行。
- `frontend/src/styles.css`：主题变量、基础排版和分数阈值标注；页面布局使用 Tailwind，避免追加全局按钮或输入框覆盖规则。

工作台提供六个页面：

- `/tasks`：创建和查看任务，选择 Workflow、ReAct、Plan-and-Execute 或多 Agent。
- `/runs/{run_id}`：结果、证据、计划、审批、checkpoint 和 SSE 事件轨迹。
- `/knowledge`：原 RAG 问答与检索漏斗，四种检索模式、可点击引用和拒答解释。
- `/research`：拆题补证研究，区分冻结回放与实时网络。
- `/tools`：Python 和浏览器任务入口、代码及执行产物。
- `/experiments`：原 18 题指标、Agent 对照与 JSON 报告下载。

后端接口：`POST /api/ask`（单问，返回完整 RAGTrace）、`GET /api/eval`（批量评测）、`GET /api/meta`（语料、模式与当前引擎状态）、`GET /api/health`。

## Agent 演示环境

基础问答、规则规划、审批和冻结网络回放可以无 Key 运行。Python 工具需要 Docker，浏览器工具需要 Chromium 或已安装的 Google Chrome。

```bash
# 启动 Docker Desktop，或已安装的 Colima
colima start
docker build -t knowsource-python:latest sandbox/python

# 没有本机 Google Chrome 时安装 Playwright Chromium
python -m playwright install chromium

# 编译六页工作台后，FastAPI 同时提供前端和 API
cd frontend
npm install
npm run build
cd ..
KNOWSOURCE_OFFLINE=true python -m uvicorn backend.app.api:app --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000/tasks`。开发时也可另启 Vite，访问 `http://127.0.0.1:5174`。浏览器工具默认访问同端口 `/demo/expense`，因此使用前先完成前端构建。

在「工具」页创建差旅任务，查看计划与计算代码，批准 Python 执行后再批准表单动作。计算读取 `data/datasets/trip_options.csv`，不使用实时搜索摘要作报价。最终申请用任务识别码回读，重复识别码不会重复创建记录。

完整演示：进入「工具」→「新建工具任务」→展开「人工审批」→依次批准代码、五个字段和提交。结果顶部显示 CSV 计算的金额和真实申请编号，引用与截图可展开查看。「任务」页可选择四种引擎及故障场景；「研究」页可直接新建拆题补证任务。

`planner_mode=demo` 是明确的规则演示；`planner_mode=llm` 使用服务端配置的模型，缺 Key 会报告依赖不可用。`source_mode=replay` 只匹配 `fixtures/web/tavily_replay.json` 中的确切查询，未匹配会返回证据缺口；其中的虚构观察不代表实时搜索。实时 Tavily 需要另填 `TAVILY_API_KEY`。

运行数据保存到 `data/runtime/`，业务账本是 `app.db`，图 checkpoint 使用独立 SQLite，产物按内容指纹存储。可以用 `KNOWSOURCE_RUNTIME_DIR` 切换独立演示目录。浏览器显示模式由 `KNOWSOURCE_BROWSER_HEADLESS` 控制，服务器的浏览器目标地址由 `KNOWSOURCE_BROWSER_BASE_URL` 控制。

审批等待不消耗活动执行时间。进程异常退出后，执行租约到期会把运行标为中断并清理该运行的 Python 容器；生产默认租约 30 秒。浏览器填写值不跨进程保存，恢复会重新观察并重新批准填写；提交回执不明时先回读核对，禁止直接重试。容器内还有独立超时，宿主进程退出后不会无限执行。

## 命令行任务与验收

任务命令连接已经启动的后端，沿用其账本和浏览器：

```bash
python -m backend.app.cli run "高铁交通报销条件是什么" --preset react
python -m backend.app.cli resume <run_id>
python -m backend.app.cli experiment
python -m backend.app.cli experiment --id <experiment_id> --output .trae/runs/experiment.json
```

独立验收命令从项目根目录执行：

```bash
# 12 个受控故障场景：冻结工具响应 + 实际 SQLite checkpoint
KNOWSOURCE_OFFLINE=true python -m backend.app.cli runtime-eval

# 以下使用真实 Docker/Chrome；HTTP 与界面验收需要后端已启动
PYTHONPATH=. python scripts/validate_docker.py --docker-host "${DOCKER_HOST:-unix:///var/run/docker.sock}"
PYTHONPATH=. python scripts/validate_workbench.py
PYTHONPATH=. python scripts/validate_workbench.py --scenario unknown-effect-reconcile \
  --skip-screenshots --output .trae/runs/unknown-effect
PYTHONPATH=. python scripts/validate_ui_actions.py
PYTHONPATH=. python scripts/validate_inputs.py
PYTHONPATH=. python scripts/validate_browser.py
KNOWSOURCE_OFFLINE=true PYTHONPATH=. python scripts/validate_recovery.py
```

Docker Desktop 可省略 `--docker-host`；Colima 可先设 `export DOCKER_HOST="unix://$HOME/.colima/default/docker.sock"`。恢复脚本自动发现本机 Docker 地址，并真实终止它自己启动的隔离测试进程。`validate_browser.py` 会只读访问白名单内 Python 官方文档；其它验收使用本地页面及冻结数据。脚本输出保存在 `.trae/runs/`，不会删除已有业务历史。

## 可选在线增强（M4）

在线能力默认关闭，需要时再配置；无 Key 可运行离线问答、规则任务和冻结回放。

```bash
# 1. 复制模板并填入真实 Key（.env 已在 .gitignore，不会被提交）
cp .env.example .env
```

只需填**一个硅基流动 Key**，向量与对话生成共用（同一 `base_url`，仅 `model` 不同）：

| 变量 | 用途 | 默认模型 | 接口 |
| --- | --- | --- | --- |
| `SILICONFLOW_API_KEY` | 统一鉴权，向量 + 生成共用 | — | — |
| `SILICONFLOW_EMBED_MODEL` | 向量化 | `BAAI/bge-m3` | `POST /embeddings` |
| `SILICONFLOW_CHAT_MODEL` | 对话生成 | `deepseek-ai/DeepSeek-V3.1` | `POST /chat/completions` |

chat 模型可在[硅基流动模型广场](https://cloud.siliconflow.cn/models)替换为任意 OpenAI 兼容模型 ID，只改 `.env` 不动代码。需要直连 DeepSeek 时，在 `.env` 末尾取消注释 `DEEPSEEK_API_KEY` 即可覆盖生成侧（向量仍走硅基流动），这是保留的应急切换路径，默认不启用。

实时网络检索另填同一个 `.env` 中的 `TAVILY_API_KEY`。填写后重启后端，让运行器加载新配置：

```bash
KNOWSOURCE_OFFLINE=false python -m uvicorn backend.app.api:app --host 127.0.0.1 --port 8000

# 另一个终端：模型规划 + 真实来源（会消耗模型/搜索额度）
python -m backend.app.cli run "普通员工乘坐高铁和飞机的报销条件是什么？" \
  --preset plan_execute --planner llm --source live
```

任务页将「规划器」设为 `llm`、「来源」设为 `live`；自定义目标时「场景」选「不使用预置场景」。Workflow 保持固定本地 RAG 流程，只把生成交给在线模型；ReAct、Plan-and-Execute 与多 Agent 由模型作结构化决定和合成。运行器本地检索仍复用确定性索引，知识页在线向量与生成独立启用。任务详情记录每次 chat 调用的供应商、模型、操作与实际 token；费用没有账单口径时保持未知。

问题应直接描述业务需求。Workflow 保留原相关性阈值，冗长说明可能使分数不足并在模型调用前拒答。模型回答必须附可核验引用，数字、术语和单位不得任意换写；不合格合成最多带校验反馈重试一次，仍不合格则报告失败。

两个模型接口均为 OpenAI 兼容 REST，模型客户端用标准库 `urllib` 实现；新增任务 CLI 和验收脚本使用 `httpx`。

**安全与回退约定：**

- 密钥只从环境变量 / 本地 `.env` 读取，代码与日志中不出现明文；`/api/meta` 仅返回掩码（如 `sk-1...cdef`）。
- Key 留空即关闭在线能力：向量回退 `HashingEmbedder`、生成回退 `ExtractiveGenerator`。
- 配了 Key 但断网 / 超时 / Key 失效：建库期向量失败整套回退离线哈希（`embedder_mode=hashing-fallback`），生成期失败当次降级离线抽取（`fallback_reason` 记录原因），链路不中断。
- 即便走在线 chat 生成，外层 `Guardrail` 双闸门不变，LLM 编造的数字/术语仍会被原文包含性断言拦截。
- 当前生效引擎可在工作台右上角徽章查看（悬停显示模型名与掩码 Key），或读 `GET /api/meta` 的 `engine` 字段。


## 一次问答的完整链路

```
问题
  → 查询理解：中文分词 + 同义词扩展 + 意图分类（fact/procedure）
  → 三路召回：BM25 关键词 / 向量语义 / 标题结构，各自取 TopN
  → RRF 融合：多路排名融合为统一候选
  → rerank：IDF 加权覆盖率 + 词邻近度 + 标题命中加权
  → PRF：从初检结果挖高 IDF 新词，仅用于召回、不参与相关性判定
  → 父块回溯：从命中的子块回到完整小节
  → 闸门一（阈值）：top1 分数低于阈值直接拒答
  → 抽取式生成：按词覆盖度抽原句，带 [n] 角标引用
  → 闸门二（忠实度）：答案中的数字/术语必须能在证据原文核验
  → 带引用回答 或 安全拒答
```

全程产出 `RAGTrace`，记录每一路召回数、RRF 排名、rerank 分数、拒答原因、耗时，可直接用于后续前端漏斗可视化。

## 关键设计决策

- **确定性拒答，不靠 LLM 评判。** rerank 分数低于 `reject_threshold` 即拒答。当前阈值 0.13 落在干净分界带：18 用例中拒答题 top1 最高 0.126、应答題最低 0.142。
- **PRF 与判定隔离。** PRF 扩展词只进召回、不进 rerank 评分，避免「拒答题的噪声初检自我实现式虚高」。
- **忠实度断言剥离引用角标。** `[1]` 是格式不是事实，提取 claim 前先移除，防止角标数字被误判为无依据断言。
- **引用覆盖率下限。** 弱相关 parent（最佳句覆盖率低于 `citation_min_coverage`）不产出引用，控制答案信噪比。
- **配置驱动。** 切分尺寸、路数、阈值、权重全部集中在 `backend/app/settings.py`，新增语料或调参不改执行器代码。
- **向量存储自研。** 内存 numpy 余弦检索，VectorStore 协议化；SQLite 用于新增任务账本和图 checkpoint。

## 目录结构

```
backend/app/
  settings.py              集中配置（所有易变参数的唯一来源）
  cli.py                   命令行入口（ask / eval / runtime-eval / run / resume / experiment）
  api.py                   FastAPI 路由（/api/ask、/api/eval、/api/meta）
  pipeline/
    tokenizer.py           中文 bi-gram + 英文/数字分词
    parser.py              Markdown 解析，提取标题层级与 acl_tags
    chunker.py             父子两级切分
    embedder.py            确定性哈希向量（无模型）
    query_understanding.py 同义词扩展 + 意图分类 + QueryPlan
    retrieval.py           三路召回 + RRF + rerank + PRF + 父块回溯
    generator.py           抽取式生成与引用组装
    guardrail.py           claim 提取与双闸门断言
    rag.py                 KnowledgeBase 构建与 RAGPipeline 编排
  store/
    bm25_index.py          手写 Okapi BM25
    vector_store.py        numpy 余弦检索
    structure_index.py     标题路径召回
  llm/                     可选在线增强（M4，无 Key 自动回退）
    config.py              .env / 环境变量读取与密钥掩码
    http_client.py         标准库 urllib 的 OpenAI 兼容客户端
    embedders.py           OpenAIEmbedder（bge-m3，同 Embedder 协议）
    generators.py          LLMGenerator（OpenAI 兼容 chat）+ FallbackGenerator
    factory.py             按 Key 选择在线/离线引擎
  eval/                    离线评测体系（M2，确定性指标）
    ground_truth.py        定位符解析期望 parent、child→parent 映射
    metrics.py             Hit@k / MRR / nDCG / 要点覆盖 / 混淆矩阵
    threshold.py           拒答阈值扫描曲线与最优点
    attribution.py         badcase 四分类决策树
    runner.py              评测编排、EvalReport 与 A/B diff
  runtime/                 运行账本、图、规划器、审批、恢复与预算
  tools/                   检索、网络、Docker Python、Playwright 原子工具
  demo/                    虚构申请持久化与服务器演示输入
frontend/                  Vite + React + TS 六页工作台
data/
  corpus/                  4 份虚构「星澜科技」制度语料
  synonyms.json            同义词组
  eval_set.json            18 条评测用例（15 应答 + 3 拒答）
fixtures/web/              明确标注的冻结网络观察
sandbox/python/            非 root Python 执行镜像
tests/                     单元和接口测试（在线层 mock、评测确定性）
.env.example               在线模型配置模板（真实 .env 不入库）
```
