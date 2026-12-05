# 知源 KnowSource

[![CI](https://github.com/firefire-me/knowsource/actions/workflows/ci.yml/badge.svg)](https://github.com/firefire-me/knowsource/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

**Offline-first Agentic RAG workbench for enterprise knowledge — 离线优先的企业知识库 Agent 工作台。**

**▶ 线上地址（在线 Demo，免 Key 直接体验）：http://39.98.49.126:8000**

不依赖任何 API Key 即可在本地完整运行：内置确定性检索内核（哈希向量 + 抽取式生成），把混合检索、双闸门防幻觉、四种 Agent 控制流、人工审批与故障恢复做成了一个可演示、可测试、可复现实验的全栈系统。配置一个 OpenAI 兼容的 Key 后可平滑升级为向量检索与 LLM 生成，**在线调用失败时自动降级回离线内核，链路不中断**。

> 个人独立设计与开发的开源项目。仓库内公司制度、行程与申请数据均为虚构演示数据。

---

## 亮点

- **零 Key 可跑的完整 RAG**：中文分词、同义词扩展、三路召回、RRF 融合、rerank、拒答闸门全部自研，无外部模型也能完成带引用问答与安全拒答，断网环境照样演示。
- **手写检索引擎，而非框架黑盒**：手写 Okapi BM25、内存 NumPy 向量检索、标题结构召回，经 RRF 融合后用 IDF 加权覆盖率 + 词邻近度 rerank；PRF 扩展词只进召回、不参与判定，避免噪声自我实现。
- **双闸门防幻觉**：相关性阈值闸门 + 数字/术语忠实度断言，拒答与事实核验均为确定性规则，不依赖 LLM 自评；18 题评测集上幻觉放行 = 0。
- **四种 Agent 范式同一套底座**：基于 LangGraph 实现 Workflow / ReAct / Plan-and-Execute / Multi-Agent，SQLite checkpoint 持久化，支持暂停恢复、执行租约、幂等写入与多级人工审批。
- **真实工具调用闭环**：Docker 沙箱执行 Python、Playwright 浏览器操作（域名白名单 + 只读观察 + 表单动作逐字段审批），外部副作用一律"先回读核对、禁止盲目重试"。
- **评测驱动开发**：140 项回归测试 + 18 题离线评测集，提供 Hit@k / MRR / nDCG / 要点覆盖 / 闸门混淆矩阵、badcase 四分类归因、阈值扫描与 A/B 对照，一条 CLI 命令完整复现。

## 在线 Demo

- 地址：**http://39.98.49.126:8000**（离线模式，无需任何 Key，Chrome / Edge 直接打开）
- 演示实例运行于 2C2G 云服务器，语料为仓库内虚构的「星澜科技」制度数据，容器重启后运行时数据自动清空
- 可直接体验：`/knowledge` 带引用问答与检索漏斗、`/tasks` 四种 Agent 引擎、`/experiments` 离线评测指标
- 线上实例跟随 `main` 分支自动更新：代码 push 后由 GitHub Actions 经 SSH 流水线自动构建并部署，无需人工登录服务器

### Docker 一键部署

仓库提供多阶段 Dockerfile（Node 阶段构建前端 → Python slim 运行时，非 root 用户，内置 HEALTHCHECK）：

```bash
# 克隆仓库后一条命令完成构建与后台启动
docker compose up -d --build

# 国内服务器可指定 PyPI 镜像加速依赖安装
docker compose up -d --build --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

# 或使用一键脚本（root / sudo），自动检查 Docker、更新代码并做健康轮询
sudo bash deploy.sh
# 国内网络：sudo PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ bash deploy.sh
```

启动后在云控制台防火墙放行 TCP 8000，访问 `http://<服务器公网IP>:8000`。容器配置 `restart: unless-stopped`，宿主机 Docker 开机自启后服务自动恢复。

## 界面预览

**知识检索：带角标引用的回答，以及可展开的混合检索漏斗（三路召回 → RRF → rerank → 阈值闸门）**

![知识检索与引用溯源](docs/screenshots/knowledge.png)

**任务工作台：四种 Agent 引擎、规划器与证据来源选择**

![任务工作台](docs/screenshots/tasks.png)

**运行详情：结果与引用、状态预算、人工审批、Checkpoint 恢复点与事件轨迹**

![运行详情](docs/screenshots/run-detail.png)

**离线评测：18 题指标卡与逐题闸门判定，闸门准确率 100%、幻觉放行 0**

![离线评测与逐题归因](docs/screenshots/experiments.png)

## 技术栈

| 层 | 选型 |
| --- | --- |
| 后端 | Python 3.12、FastAPI、LangGraph、SQLite（运行账本 + 图 checkpoint）、NumPy |
| 检索引擎 | 手写 BM25 / RRF / rerank / PRF、父子两级切分、可插拔向量存储协议 |
| Agent 与工具 | LangGraph 状态图、Docker Python 沙箱、Playwright 浏览器、SSE 事件流 |
| 前端 | React 19、TypeScript、Vite、Tailwind CSS 4、shadcn/ui（Radix） |
| 可选在线能力 | OpenAI 兼容接口（bge-m3 向量、DeepSeek-V3.1 生成）、Tavily 联网检索 |
| 工程化 | unittest（140 项）、故障注入验收脚本、配置集中管理、`.env` 密钥隔离 |

## 快速开始

环境要求：Python 3.12+、Node.js 20.19+ 或 22.12+；Docker 与浏览器仅在使用代码/浏览器工具时需要，基础问答无需安装。

```bash
# 1. 获取项目
git clone https://github.com/firefire-me/knowsource.git
cd knowsource

# 2. 创建虚拟环境并安装后端依赖
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt

# 3. 构建前端
cd frontend
npm ci
npm run build
cd ..

# 4. 启动完整工作台（离线模式，无需任何 Key）
# Windows (PowerShell):
$env:KNOWSOURCE_OFFLINE="true"
# macOS / Linux:
export KNOWSOURCE_OFFLINE=true
python -m uvicorn backend.app.api:app --host 127.0.0.1 --port 8000
```

打开 **http://127.0.0.1:8000/tasks** 即可使用：在「知识」页询问"一线城市住宿标准是多少"体验带引用问答，或在「任务」页选择规则规划与四种 Agent 引擎。

常用命令：

```bash
# 后端全量回归（在线层全程 mock，不发真实请求）
python -m unittest discover -s tests

# 单问演示：打印完整检索漏斗与引用溯源
python -m backend.app.cli ask "晚上加班到很晚才回家，打车的钱公司能报吗？"

# 评测报告：检索/生成/闸门指标 + badcase 归因 + 阈值扫描
python -m backend.app.cli eval

# A/B 对照：bm25 相对 hybrid 的指标差异与逐题翻转
python -m backend.app.cli eval --mode hybrid --compare bm25
```

`ask` 支持 `--mode {hybrid,bm25,vector,structure}` 切换检索策略，便于对比单路与混合检索的实际效果。

## 系统架构

### 一次问答的完整链路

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

全程产出 `RAGTrace`，记录每一路召回数、RRF 排名、rerank 分数、拒答原因与耗时，直接驱动前端检索漏斗可视化。

### 四种 Agent 控制流

在同一套运行账本、工具网关与审批机制上可切换：

- **Workflow**：固定本地 RAG 流程，仅把生成环节交给可选在线模型；
- **ReAct**：模型驱动的观察-思考-行动循环；
- **Plan-and-Execute**：先产出结构化计划再逐步执行，支持计划版本化；
- **Multi-Agent**：子图命名空间隔离，子 Agent 只接收各自的证据，失败不上抛为成功。

规则规划（`planner_mode=demo`）与冻结网络回放完全离线且结果可复现；模型规划（`planner_mode=llm`）在缺 Key 时显式报告依赖不可用，而不是静默伪造结果。

### 工具执行与人工审批

- Python 代码在非 root Docker 容器内执行，仅挂载只读任务输入并固定镜像 ID，独立超时兜底；
- 浏览器工具默认只能访问白名单域名，观察结果与填写动作分离，表单字段逐个审批后才允许提交；
- 审批等待不占用执行租约时间；进程崩溃后租约到期自动把运行标记为中断并清理容器，恢复时重新观察、重新批准；
- 提交回执不明时先按业务识别码回读核对，重复识别码不会重复创建记录，杜绝盲目重试导致的重复副作用。

## 离线评测体系

所有指标由确定性程序计算，同一输入永远得到同一结果，代码位于 `backend/app/eval/`。

**三层指标：**

- **检索质量**（parent 小节级，仅应答題）：Hit@k、MRR、nDCG@k。ground truth 使用 `{doc, heading_contains}` 人类可读定位符而非易变的 chunk_id，与切分策略解耦；
- **生成质量**：答案对 `key_points` 的子串覆盖率，衡量要点完整性；
- **闸门质量**：`should_answer × 实际拒答` 的混淆矩阵与准确率、精确率、召回率、F1。

当前 18 题（15 应答 + 3 拒答）实测结果：

| 维度 | 指标 |
| --- | --- |
| 检索 | Hit@1 = 0.733，Hit@3 / Hit@5 = 1.000，MRR = 0.856，nDCG@3 = 0.893 |
| 生成 | 答案要点平均覆盖率 = 0.933 |
| 闸门 | TP = 15 / TN = 3 / FP = 0 / FN = 0，准确率与 F1 均为 1.000 |

**badcase 四分类归因**（固定决策树，每题定位唯一责任环节）：

| 类别 | 含义 |
| --- | --- |
| `retrieval_miss` | 期望小节连三路召回并集都没进，问题在召回 |
| `rank_failure` | 召回到了但 rerank 后没进最终父块/被阈值拦下，问题在排序 |
| `generation_gap` | 检索与闸门正常，但答案没覆盖全部 key_points，问题在生成 |
| `guardrail_error` | 拒答题被放行（幻觉），问题在闸门 |

**阈值扫描**：在 0.05–0.30 区间逐点重算闸门判定，输出准确率/F1 权衡曲线并给出数据最优阈值，替代凭经验拍板。实测最优阈值为 0.13（F1 = 1.0）：降到 0.10 出现 1 个幻觉放行，升到 0.20 产生 3 个过度保守。

评测也跑出过真实的方法论发现：`vpn_troubleshoot` 一题被归为 `generation_gap`——期望小节已排第 2 召回，但抽取式生成按查询词覆盖度选句，漏掉了问题中未出现却属于答案的"证书/系统时间"要点，这正是接入 LLM 生成可改善的方向，而非盲目堆模型。

## 可选在线增强与自动降级

在线能力默认关闭。复制 `.env.example` 为 `.env`，填入**一个硅基流动 Key** 即可同时启用 bge-m3 向量与 OpenAI 兼容 chat 生成（默认 DeepSeek-V3.1，模型 ID 可仅通过配置替换）；实时联网检索另填 Tavily Key。

安全与降级约定：

- 密钥只从环境变量/本地 `.env` 读取，接口仅返回掩码（如 `sk-1...cdef`），日志中不出现明文；
- Key 留空即关闭在线能力：向量回退 `HashingEmbedder`、生成回退 `ExtractiveGenerator`；
- 配了 Key 但断网、超时或 Key 失效：建库期向量失败整套回退离线哈希，生成期失败当次降级离线抽取，`fallback_reason` 记录原因；
- 即便走 LLM 生成，外层双闸门不变，模型编造的数字与术语仍会被原文包含性断言拦截；
- 当前生效引擎可在工作台右上角徽章或 `GET /api/meta` 查看。

## 工程实践与可靠性

- **140 项回归测试**：覆盖检索、评测、运行时引擎、HTTP 契约、仓储幂等、工具网关与验收脚本，在线层全部 mock；
- **12 个受控故障注入场景**：冻结工具响应配合真实 SQLite checkpoint，验证中断恢复、租约竞争、审批幂等与未知结果对账；
- **配置驱动**：切分尺寸、召回路数、阈值、权重集中在 `backend/app/settings.py`，调参与新增语料不改执行器代码；
- **产物安全**：按内容指纹存储运行产物，符号链接读取被拒绝，本机密钥、运行账本与调试日志均不入库。

## 网页工作台

六个页面覆盖完整工作流：`/tasks`（创建任务、选择四种引擎与故障场景）、`/runs/{id}`（结果、证据、计划、审批、checkpoint 与 SSE 事件轨迹）、`/knowledge`（RAG 问答与检索漏斗）、`/research`（拆题补证研究）、`/tools`（Python 与浏览器任务）、`/experiments`（评测指标与 JSON 报告下载）。

开发模式下后端运行于 8000 端口、Vite 前端运行于 5174 端口（`/api` 已代理）：

```bash
cd frontend
npm install
npm run dev
```

## 目录结构

```
backend/app/
  settings.py              集中配置（所有易变参数的唯一来源）
  cli.py                   命令行入口（ask / eval / runtime-eval / run / resume / experiment）
  api.py / runtime_http.py FastAPI 路由与运行时 HTTP 契约
  pipeline/                分词、解析、父子切分、哈希向量、查询理解、检索、生成、双闸门
  store/                   手写 Okapi BM25、NumPy 向量检索、标题结构索引
  llm/                     可选在线增强：OpenAI 兼容客户端与无 Key 自动回退
  eval/                    指标、阈值扫描、badcase 归因、A/B 评测编排
  runtime/                 状态图、规划器、运行账本、审批、租约与故障场景
  tools/                   知识检索、网络、Docker Python、Playwright 原子工具与网关
  demo/                    虚构申请持久化与服务器演示输入
frontend/                  Vite + React 19 + TypeScript 六页工作台
data/
  corpus/                  4 份虚构「星澜科技」制度语料
  eval_set.json            18 条评测用例（15 应答 + 3 拒答）
fixtures/web/              明确标注的冻结网络观察
sandbox/python/            非 root Python 执行镜像
scripts/                   Docker、浏览器、恢复与 UI 验收脚本
tests/                     140 项单元与接口测试
.env.example               在线模型配置模板（真实 .env 不入库）
```

## 当前限制

- 检索与闸门指标基于 18 道固定演示题，不能外推为真实企业数据上的准确率；中文语义相关性与时效性校验仍需加强；
- 带有"查询"等泛词的问题仍可能误命中无关制度，规则任务与冻结回放用于可复现演示，天气、实时价格等知识库外信息不作为可靠事实来源；
- Docker 代码执行、浏览器任务与在线模型依赖各自运行环境；当前为单机原型，尚未实现真实企业级多租户权限控制。

## Roadmap

- 端到端操作演示 GIF（工作台界面截图见上文）；
- 评测集从 18 题扩充至 50+，引入难负例与跨文档推理题；
- 检索相关性优化：同义词数据扩充、语义向量与规则召回的权重消融实验；
- 多用户与权限模型原型，补齐多租户隔离；
- 英文版本文档与架构说明。

## License

MIT
