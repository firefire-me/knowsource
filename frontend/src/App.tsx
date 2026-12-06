import { Badge } from "@/components/ui/badge";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import ActionBar from "@/components/ActionBar";
import Panel from "@/components/Panel";
import Field from "@/components/Field";
import { Textarea } from "@/components/ui/textarea";
import { Input } from "@/components/ui/input";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BellRing,
  CheckCircle2,
  ClipboardCheck,
  Cpu,
  Database,
  FileDown,
  FlaskConical,
  History,
  ListChecks,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Search,
  Square,
  TerminalSquare,
  WifiOff,
  Wrench,
  XCircle,
} from "lucide-react";
import {
  ask,
  browserContinue,
  browserHandoff,
  createExpense,
  createRun,
  decideApproval,
  getCapabilities,
  getExperiments,
  getMeta,
  getRun,
  getRunEvents,
  listExpenses,
  listRuns,
  reconcileRun,
  runAction,
  runExperiments,
} from "./api";
import type {
  Approval,
  BrowserSession,
  CapabilitiesResponse,
  Evidence,
  ExpenseRecord,
  ExperimentPayload,
  Meta,
  PlannerMode,
  RAGTrace,
  Run,
  RunEvent,
  RunPreset,
  RunStatus,
  SourceMode,
  ToolCall,
} from "./types";
import RetrievalFunnel from "./components/RetrievalFunnel";
import AnswerPanel from "./components/AnswerPanel";
import Collapsible from "./components/Collapsible";
import EvalPanel from "./components/EvalPanel";
import SelectControl from "./components/SelectControl";

const EXAMPLES = [
  "出差住酒店一晚上最多能报销多少钱？",
  "晚上加班到很晚才回家，打车的钱公司能报吗？",
  "忘记登录密码了应该怎么办？",
  "公司食堂中午都提供哪些菜？",
];

const PRESETS: { id: RunPreset; label: string; hint: string }[] = [
  { id: "workflow", label: "传统 Workflow", hint: "固定检索和合成路径" },
  { id: "react", label: "Agentic ReAct", hint: "边观察边选下一步" },
  { id: "plan_execute", label: "Plan Execute", hint: "先计划再执行" },
  { id: "multi_agent", label: "Multi Agent", hint: "取证分支协作" },
];

const PLANNER_LABEL: Record<PlannerMode, string> = { demo: "规则规划", llm: "模型规划" };
const SOURCE_LABEL: Record<SourceMode, string> = { replay: "预置资料", live: "实时获取" };

const NAV = [
  { path: "/tasks", label: "任务", icon: ListChecks },
  { path: "/knowledge", label: "知识", icon: Database },
  { path: "/tools", label: "工具", icon: Wrench },
  { path: "/experiments", label: "实验", icon: FlaskConical },
];

const TERMINAL: RunStatus[] = ["completed", "failed", "cancelled"];
const RUNS_REFRESH_MS = 1500;
const ACTIVE_RUN_STATUSES: RunStatus[] = ["queued", "running", "cancelling"];

function isTerminal(status?: RunStatus) {
  return status ? TERMINAL.includes(status) : false;
}

function newRequestKey(prefix: string) {
  const suffix =
    typeof crypto !== "undefined" && "randomUUID" in crypto
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  return `${prefix}-${suffix}`;
}

function formatTime(value?: string) {
  if (!value) return "未记录";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString("zh-CN", { hour12: false });
}

function compactJson(value: unknown) {
  if (value == null) return "无";
  return JSON.stringify(value, null, 2);
}

function getRecordId(record: ExpenseRecord) {
  return record.expense_id ?? record.record_id ?? record.application_id ?? record.id ?? record.submission_key ?? "未返回编号";
}

function yuanToFen(raw: string): number | null {
  const text = raw.trim();
  const match = /^(\d+)(?:\.(\d{0,2}))?$/.exec(text);
  if (!match) return null;
  const yuan = Number(match[1]);
  const cents = Number((match[2] ?? "").padEnd(2, "0"));
  return yuan * 100 + cents;
}

const STATUS_LABEL: Record<RunStatus, string> = {
  queued: "排队中",
  running: "运行中",
  paused: "已暂停",
  waiting_input: "等待输入",
  interrupted: "可恢复",
  cancelling: "取消中",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
};

function EngineBadge({ meta }: { meta: Meta }) {
  const e = meta.engine;
  const online = e.siliconflow.enabled || e.chat.enabled;
  const emb = e.siliconflow.enabled ? "bge-m3" : "哈希向量";
  const gen = e.chat.enabled
    ? e.chat.provider === "deepseek"
      ? "DeepSeek"
      : "硅基流动 LLM"
    : "抽取生成";
  if (!online) {
    return (
      <Badge variant="outline" className="offline-badge h-auto gap-1.5 rounded-full border-border bg-card px-3.5 py-1.5 font-mono text-xs text-primary">
        <WifiOff size={13} />
        <span className="dot size-[7px] shrink-0 rounded-full bg-primary shadow-[0_0_8px_var(--primary)]" />
        离线内核 · {emb} + {gen}
      </Badge>
    );
  }
  return (
    <Badge variant="outline"
      className="online-badge h-auto gap-1.5 rounded-full border-primary/50 bg-primary/10 px-3.5 py-1.5 font-mono text-xs text-primary"
      title={`向量：${e.siliconflow.model}（${e.siliconflow.key_masked}）｜生成：${e.chat.model}（${e.chat.key_masked}）`}
    >
      <Cpu size={13} />
      <span className="dot size-[7px] shrink-0 rounded-full bg-primary shadow-[0_0_8px_var(--primary)] online" />
      在线增强 · {emb} + {gen}
    </Badge>
  );
}

function StatusBadge({ status }: { status: RunStatus | string }) {
  const tone = status === "completed" ? "bg-primary/10 text-primary" : status === "failed" || status === "cancelled" ? "bg-red-400/10 text-red-400" : "bg-amber-400/10 text-amber-400";
  return <Badge variant="outline" className={`status-badge h-6 rounded-md border-transparent font-mono text-xs ${tone}`}>{STATUS_LABEL[status as RunStatus] ?? status}</Badge>;
}

function ApiError({ message }: { message: string }) {
  if (!message) return null;
  return (
    <Alert className="error-box mb-4 flex items-start gap-2 border-red-400/35 bg-red-400/10 px-3.5 py-3 text-sm text-red-400" role="alert">
      <AlertTriangle size={15} /> {message}
    </Alert>
  );
}

function LoadingLine({ children }: { children: string }) {
  return (
    <div className="loading mb-4 flex items-center gap-2 py-3 text-sm text-muted-foreground">
      <Loader2 size={15} className="spin animate-spin motion-reduce:animate-none" /> {children}
    </div>
  );
}

function EmptyState({
  title,
  body,
  action,
}: {
  title: string;
  body: string;
  action?: { label: string; onClick: () => void; disabled?: boolean };
}) {
  return (
    <div className="empty-hint flex min-h-[220px] flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border px-4 py-9 text-center text-muted-foreground [&_p]:text-sm">
      <p className="empty-title font-semibold text-foreground">{title}</p>
      <p>{body}</p>
      {action && (
        <Button variant="default" className="primary-action w-full font-semibold sm:w-auto" onClick={action.onClick} disabled={action.disabled}>
          <Play size={14} /> {action.label}
        </Button>
      )}
    </div>
  );
}

function PageHeader({ title, eyebrow, children }: { title: string; eyebrow: string; children?: React.ReactNode }) {
  return (
    <div className="page-head mb-5 flex min-w-0 flex-col justify-between gap-5 lg:flex-row lg:items-end [&_h2]:mt-0.5 [&_h2]:text-2xl [&_h2]:leading-tight [&_h2]:font-semibold">
      <div>
        <p className="eyebrow font-mono text-xs text-primary uppercase [overflow-wrap:anywhere]">{eyebrow}</p>
        <h2>{title}</h2>
      </div>
      {children && <ActionBar className="page-actions grid w-full grid-cols-2 gap-3 sm:flex sm:w-auto [&>.field]:order-first [&>.field]:col-span-2 [&>button:only-child]:col-span-2 sm:[&>.field]:order-none">{children}</ActionBar>}
    </div>
  );
}

function ResultPanel({ run }: { run: Run }) {
  const trace = run.result?.trace;
  const citations = run.result?.citations ?? run.evidence ?? [];

  return (
    <Panel className="section result-section border-primary/25 [&>.section]:mt-3 [&>.section]:mb-0 [&>.section]:border-0 [&>.section]:bg-transparent [&>.section]:p-0" aria-labelledby="result-title">
      <div className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold" id="result-title">
        <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">R</span>
        结果
        <span className="sub text-xs font-normal text-muted-foreground">最先展示结论，执行过程在下方折叠</span>
      </div>
      {run.error?.message && (
        <Alert className="error-box mb-4 flex items-start gap-2 border-red-400/35 bg-red-400/10 px-3.5 py-3 text-sm text-red-400">
          <XCircle size={15} /> {run.error.code ? `${run.error.code}: ` : ""}
          {run.error.message}
        </Alert>
      )}
      {trace ? (
        <>
          <AnswerPanel trace={trace} />
          <Collapsible
            title="查看检索过程"
            summary={`${trace.retrieval_mode} 模式 · 阈值 ${trace.threshold} · top1 ${trace.top_score}`}
          >
            <RetrievalFunnel trace={trace} />
          </Collapsible>
        </>
      ) : run.result?.answer_text || run.result?.summary ? (
        <>
          <p className="answer-text mt-3.5 mb-1.5 text-[15px] leading-[1.9]">{run.result.answer_text ?? run.result.summary}</p>
          {citations.length > 0 && (
            <Collapsible title="引用依据" summary={`${citations.length} 条证据`}>
              <EvidenceList evidence={citations} />
            </Collapsible>
          )}
          {(run.result?.artifacts?.length ?? 0) > 0 && (
            <Collapsible title="执行产物与截图" summary={`${run.result?.artifacts?.length} 个文件`}>
            <div className="artifact-grid grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
              {run.result?.artifacts?.map((artifact) => (
                <a
                  key={artifact.artifact_id}
                  className="artifact-link flex min-w-0 items-center gap-2 rounded-lg border border-border bg-background p-3 text-primary [overflow-wrap:anywhere]"
                  href={`/api/artifacts/${encodeURIComponent(artifact.artifact_id)}`}
                >
                  <FileDown size={14} /> {artifact.filename ?? artifact.kind ?? artifact.artifact_id}
                </a>
              ))}
            </div>
            </Collapsible>
          )}
        </>
      ) : (
        <p className="muted text-xs leading-6 text-muted-foreground">
          当前运行还没有最终回答。可以先查看时间线、计划和工具调用；终态结果会回填到这里。
        </p>
      )}
    </Panel>
  );
}

function EvidenceList({ evidence }: { evidence: Evidence[] }) {
  if (!evidence.length) {
    return <p className="muted text-xs leading-6 text-muted-foreground">暂无证据记录。</p>;
  }
  return (
    <div className="evidence-stack flex flex-col gap-2.5">
      {evidence.map((item, index) => (
        <article className="cite-card min-w-0 rounded-lg border border-border border-l-[3px] border-l-primary bg-secondary px-3.5 py-3 [overflow-wrap:anywhere]" key={item.evidence_id ?? `${item.locator}-${index}`}>
          <div className="cite-head mb-1.5 flex items-start gap-2">
            <span className="cite-idx inline-flex size-5 shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">{index + 1}</span>
            <span className="heading text-xs text-muted-foreground">
              {item.source_type} · {item.locator}
            </span>
          </div>
          <div className="evidence text-sm leading-[1.8]">{item.quote}</div>
          {item.retrieved_at && <div className="meta-line mt-2 text-xs text-muted-foreground">获取时间：{formatTime(item.retrieved_at)}</div>}
        </article>
      ))}
    </div>
  );
}

function RunSummaryStrip({ run }: { run: Run }) {
  const used = run.budget?.used ?? {};
  return (
    <div className="summary-strip flex flex-wrap items-center gap-x-[18px] gap-y-2.5 text-xs text-muted-foreground">
      <span>
        状态 <StatusBadge status={run.status} />
      </span>
      <span>预设 {PRESETS.find((p) => p.id === run.preset)?.label ?? run.preset}</span>
      <span>模式 {PLANNER_LABEL[run.planner_mode]} / {SOURCE_LABEL[run.source_mode]}</span>
      <span>
        预算 {used.tool_calls ?? 0}/{run.budget?.max_tool_calls ?? "-"} 工具 · {used.model_steps ?? 0}/
        {run.budget?.max_model_steps ?? "-"} 步
      </span>
    </div>
  );
}

function RunPicker({
  runs,
  value,
  onChange,
}: {
  runs: Run[];
  value: string;
  onChange: (runId: string) => void;
}) {
  return (
    <Field label="选择运行" className="run-picker w-full sm:w-80">
      <SelectControl
        label="选择运行"
        value={value}
        onValueChange={onChange}
        options={[
          { value: "", label: "未选择" },
          ...runs.map((run) => {
            const goal = run.goal?.trim();
            const shortGoal = goal
              ? (goal.length > 24 ? `${goal.slice(0, 24)}…` : goal)
              : run.run_id;
            return {
              value: run.run_id,
              label: `${shortGoal} · ${STATUS_LABEL[run.status] ?? run.status}`,
            };
          }),
        ]}
      />
    </Field>
  );
}

function useRunDetails(runId: string) {
  const [run, setRun] = useState<Run | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [streamError, setStreamError] = useState("");
  const lastSeqRef = useRef(0);
  const activeRunIdRef = useRef(runId);
  activeRunIdRef.current = runId;

  const refresh = useCallback(async () => {
    if (!runId) return;
    setLoading(true);
    setError("");
    try {
      const [nextRun, nextEvents] = await Promise.all([getRun(runId), getRunEvents(runId, 0)]);
      if (activeRunIdRef.current !== runId) return;
      setRun(nextRun);
      setEvents((current) => Array.from(new Map([...current, ...nextEvents].map((event) => [event.seq, event])).values()).sort((a, b) => a.seq - b.seq));
      lastSeqRef.current = Math.max(lastSeqRef.current, ...nextEvents.map((event) => event.seq), 0);
    } catch (e) {
      if (activeRunIdRef.current !== runId) return;
      setError(e instanceof Error ? e.message : "读取运行失败");
    } finally {
      if (activeRunIdRef.current === runId) setLoading(false);
    }
  }, [runId]);

  useEffect(() => {
    setRun(null);
    setEvents([]);
    lastSeqRef.current = 0;
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (!runId || isTerminal(run?.status)) return;
    const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream?after=${lastSeqRef.current}`);
    source.onopen = () => {
      // 首次连接或断线自动重连后主动同步一次，避免错过终态事件导致状态永久停留在运行中。
      void getRun(runId).then((value) => {
        if (activeRunIdRef.current === runId) setRun(value);
      }).catch(() => undefined);
    };
    source.onmessage = (message) => {
      setStreamError("");
      try {
        const event = JSON.parse(message.data) as RunEvent;
        if (event.run_id !== runId || activeRunIdRef.current !== runId) return;
        setEvents((current) => {
          if (current.some((item) => item.seq === event.seq)) return current;
          const next = [...current, event].sort((a, b) => a.seq - b.seq);
          lastSeqRef.current = Math.max(lastSeqRef.current, event.seq);
          return next;
        });
        if (event.type.startsWith("run_") || event.type.startsWith("approval_") || ["status_changed", "tool_finished", "checkpoint_saved", "budget_exhausted"].includes(event.type)) {
          void getRun(runId).then((value) => {
            if (activeRunIdRef.current === runId) setRun(value);
          }).catch(() => undefined);
        }
      } catch {
        setStreamError("事件流返回了无法解析的数据");
      }
    };
    source.onerror = () => {
      setStreamError("事件流正在重连，将自动补齐遗漏事件");
    };
    return () => source.close();
  }, [runId, run?.status]);

  return { run, events, loading, error, streamError, refresh, setRun };
}

function TasksPage({
  runs,
  capabilities,
  capsReady,
  onRefreshRuns,
  navigate,
}: {
  runs: Run[];
  capabilities: CapabilitiesResponse | null;
  capsReady: boolean;
  onRefreshRuns: () => Promise<void>;
  navigate: (path: string) => void;
}) {
  const firstScenario = capabilities?.scenarios?.[0];
  const [goal, setGoal] = useState(firstScenario?.goal ?? "根据差旅制度和行程数据，计算可报金额并准备本地差旅申请。");
  const [preset, setPreset] = useState<RunPreset>(firstScenario?.preset ?? "multi_agent");
  const [plannerMode, setPlannerMode] = useState<"demo" | "llm">("demo");
  const [sourceMode, setSourceMode] = useState<"replay" | "live">("replay");
  const [scenarioId, setScenarioId] = useState(firstScenario?.scenario_id ?? "");
  const scenarioInitialized = useRef(Boolean(firstScenario));
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState("");
  const liveSourceReady = capabilities?.source_modes?.live ?? false;

  // 后端未配置 TAVILY_API_KEY 时，实时获取不可用，强制回退到预置资料
  useEffect(() => {
    if (sourceMode === "live" && !liveSourceReady) {
      setSourceMode("replay");
    }
  }, [liveSourceReady, sourceMode]);

  useEffect(() => {
    if (!scenarioInitialized.current && firstScenario) {
      scenarioInitialized.current = true;
      setScenarioId(firstScenario.scenario_id);
      setGoal(firstScenario.goal);
      if (firstScenario.preset) setPreset(firstScenario.preset);
    }
  }, [firstScenario]);

  const handleScenario = (id: string) => {
    scenarioInitialized.current = true;
    setScenarioId(id);
    const selected = capabilities?.scenarios?.find((scenario) => scenario.scenario_id === id);
    if (selected) {
      setGoal(selected.goal);
      if (selected.preset) setPreset(selected.preset);
    }
  };

  // 当前场景的推荐模式，仅用于 UI 提示；用户仍可手动切换到任意模式。
  const selectedScenario = capabilities?.scenarios?.find((scenario) => scenario.scenario_id === scenarioId);

  // 模式与场景是两个正交维度：手动切换模式只改变模式本身，不反向改动场景；
  // 场景的推荐模式仅在用户切换场景时单向回填（见 handleScenario）。
  const handlePresetChange = (value: string) => {
    if (!value) return;
    setPreset(value as RunPreset);
  };

  const handleCreate = async () => {
    const finalGoal = goal.trim();
    if (!finalGoal) {
      setError("请输入任务目标");
      return;
    }
    setCreating(true);
    setError("");
    try {
      const run = await createRun({
        goal: finalGoal,
        preset,
        planner_mode: plannerMode,
        source_mode: sourceMode,
        scenario_id: scenarioId || undefined,
        request_key: newRequestKey("ui-run"),
      });
      await onRefreshRuns();
      navigate(`/runs/${run.run_id}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "创建任务失败");
    } finally {
      setCreating(false);
    }
  };

  return (
    <>
      <PageHeader title="任务工作台" eyebrow="从目标到报告">
        <Button variant="outline" className="ghost-action w-full text-muted-foreground sm:w-auto" onClick={onRefreshRuns}>
          <RefreshCw size={14} /> 刷新历史
        </Button>
      </PageHeader>
      <ApiError message={error} />

      <Panel className="section result-section border-primary/25 [&>.section]:mt-3 [&>.section]:mb-0 [&>.section]:border-0 [&>.section]:bg-transparent [&>.section]:p-0">
        <div className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
          <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">N</span>
          新建运行
          <span className="sub text-xs font-normal text-muted-foreground">默认使用规则规划和预置资料</span>
        </div>
        {!capsReady ? (
          <LoadingLine>正在加载运行能力…</LoadingLine>
        ) : (
        <div className="task-composer grid gap-3.5">
          <Field label="目标" className="field wide col-span-full">
            <Textarea value={goal} onChange={(e) => setGoal(e.target.value)} rows={4} />
          </Field>
          <Field label="场景" className="field">
            <SelectControl
              label="场景"
              value={scenarioId}
              onValueChange={handleScenario}
              options={[
                { value: "", label: "不使用预置场景" },
                ...(capabilities?.scenarios ?? []).map((scenario) => ({
                  value: scenario.scenario_id,
                  label: scenario.title,
                })),
              ]}
            />
          </Field>
          <ToggleGroup type="single" value={preset} onValueChange={handlePresetChange}
            variant="outline" className="segmented grid w-full grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4" aria-label="选择预设">
            {PRESETS.map((item) => (
              <ToggleGroupItem
                key={item.id}
                value={item.id}
                className="h-auto min-h-20 min-w-0 flex-col items-start justify-center gap-1 bg-background px-3 py-3 text-left whitespace-normal data-[state=on]:border-primary/70 data-[state=on]:bg-primary/10 data-[state=on]:text-primary"
              >
                <b className="flex flex-wrap items-center gap-1.5 text-sm font-semibold">
                  {item.label}
                  {selectedScenario?.preset === item.id && (
                    <span className="rounded bg-primary/15 px-1.5 py-0.5 text-[10px] font-normal leading-none text-primary">场景推荐</span>
                  )}
                </b>
                <span className="text-xs font-normal text-muted-foreground">{item.hint}</span>
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
          <ActionBar className="inline-controls gap-3 [&>.field]:flex-1 sm:[&>.field]:flex-[0_1_200px]">
            <Field label="规划器" className="field compact w-full sm:w-[200px]">
              <SelectControl
                label="规划器"
                value={plannerMode}
                onValueChange={(value) => setPlannerMode(value as "demo" | "llm")}
                options={[
                  { value: "demo", label: PLANNER_LABEL.demo },
                  { value: "llm", label: capabilities?.planner?.llm ? PLANNER_LABEL.llm : `${PLANNER_LABEL.llm}（未就绪）`,
                    disabled: !capabilities?.planner?.llm },
                ]}
              />
            </Field>
            <Field label="来源" className="field compact w-full sm:w-[200px]">
              <SelectControl
                label="来源"
                value={sourceMode}
                onValueChange={(value) => setSourceMode(value as "replay" | "live")}
                options={[
                  { value: "replay", label: SOURCE_LABEL.replay },
                  {
                    value: "live",
                    label: liveSourceReady ? SOURCE_LABEL.live : `${SOURCE_LABEL.live}（未配置 Key）`,
                    disabled: !liveSourceReady,
                  },
                ]}
              />
            </Field>
            <Button variant="default" className="primary-action w-full font-semibold sm:w-auto" onClick={handleCreate} disabled={creating}>
              {creating ? <Loader2 size={14} className="spin animate-spin motion-reduce:animate-none" /> : <Play size={14} />} 创建并进入运行
            </Button>
          </ActionBar>
        </div>
        )}
      </Panel>

      <Panel className="section">
        <div className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
          <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">H</span>
          历史运行
          <span className="sub text-xs font-normal text-muted-foreground">来自 GET /api/runs</span>
        </div>
        {runs.length ? (
          <div className="run-list flex flex-col gap-2.5">
            {runs.map((run) => (
              <Button variant="outline" className="run-row grid h-auto w-full min-w-0 grid-cols-1 items-center gap-3 bg-background px-3.5 py-3 text-left whitespace-normal lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1.8fr)_auto] [&_b]:block [&_b]:truncate [&_div>span]:block [&_div>span]:font-mono [&_div>span]:text-xs [&_div>span]:text-muted-foreground hover:border-primary/50" key={run.run_id} onClick={() => navigate(`/runs/${run.run_id}`)}>
                <div>
                  <b>{run.goal}</b>
                  <span>{run.run_id}</span>
                </div>
                <RunSummaryStrip run={run} />
                <ArrowRight size={16} />
              </Button>
            ))}
          </div>
        ) : (
          <EmptyState title="还没有运行记录" body="创建演示任务后，这里会展示可恢复的历史运行。" />
        )}
      </Panel>
    </>
  );
}

function KnowledgePage({ meta }: { meta: Meta | null }) {
  const [question, setQuestion] = useState(EXAMPLES[1]);
  const [mode, setMode] = useState("hybrid");
  const [trace, setTrace] = useState<RAGTrace | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const resultRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (trace && !loading) {
      resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [trace, loading]);

  const handleAsk = async (q?: string) => {
    const finalQ = (q ?? question).trim();
    if (!finalQ) return;
    setQuestion(finalQ);
    setLoading(true);
    setError("");
    try {
      setTrace(await ask(finalQ, mode));
    } catch (e) {
      setError(e instanceof Error ? e.message : "请求失败");
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <PageHeader title="知识检索" eyebrow="保留原 RAG 深度">
        {meta && (
          <Badge variant="outline" className="offline-badge h-auto gap-1.5 rounded-full border-border bg-card px-3.5 py-1.5 font-mono text-xs text-primary">
            <Database size={13} />
            {meta.documents.length} 文档 · {meta.parent_count} 父块 / {meta.child_count} 子块
          </Badge>
        )}
      </PageHeader>
      <div className="ask-bar mb-3 flex flex-col items-stretch gap-2.5 sm:flex-row [&>input]:flex-1">
        <Input
          aria-label="知识库问题"
          value={question}
          placeholder="输入企业知识库问题，例如：出差住宿标准是多少？"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && handleAsk()}
        />
        <Button onClick={() => handleAsk()} disabled={loading}>
          <Search size={15} /> {loading ? "检索中" : "提问"}
        </Button>
      </div>
      <div className="mode-row mb-5 flex flex-wrap items-center gap-2">
        <span className="label mr-1 text-xs text-muted-foreground">检索模式</span>
        <ToggleGroup type="single" value={mode} onValueChange={(value) => value && setMode(value)} variant="outline"
          className="flex-wrap" aria-label="检索模式">
          {(meta?.modes ?? ["hybrid", "bm25", "vector", "structure"]).map((m) => (
            <ToggleGroupItem key={m} value={m} className="h-11 px-3 font-mono text-xs data-[state=on]:border-primary data-[state=on]:bg-primary/10 data-[state=on]:text-primary">
              {m}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      </div>
      <div className="examples mb-5 flex flex-wrap items-center gap-2">
        {EXAMPLES.map((q) => (
          <Button variant="outline" key={q} className="example-q h-auto min-h-9 max-w-full rounded-full border-dashed px-3.5 py-1.5 text-left text-xs whitespace-normal text-muted-foreground" onClick={() => handleAsk(q)}>
            {q}
          </Button>
        ))}
      </div>
      <ApiError message={error} />
      {loading && <LoadingLine>正在运行查询理解、混合检索和生成防护</LoadingLine>}
      {!loading && trace && (
        <div ref={resultRef} className="scroll-mt-4">
          <div className="result-anchor mt-1 mb-4 flex flex-wrap items-baseline gap-2.5 border-b border-border pb-3 text-base font-semibold">
            回答
            <span className="sub text-xs font-normal text-muted-foreground">
              {trace.rejected ? "闸门已拦截 · 安全拒答" : `已命中依据 · ${trace.citations.length} 条引用`}
            </span>
          </div>
          {trace.fallback_reason && (
            <Alert className="fallback-banner mb-4 flex items-start gap-2 border-amber-400/50 bg-amber-400/10 px-3.5 py-3 text-sm text-amber-400">在线模型调用失败，已自动降级离线内核（{trace.fallback_reason}）</Alert>
          )}
          <AnswerPanel trace={trace} />
          <Collapsible
            title="查看检索过程"
            summary={`${trace.retrieval_mode} 模式 · 阈值 ${trace.threshold} · top1 ${trace.top_score}`}
          >
            <RetrievalFunnel trace={trace} />
          </Collapsible>
        </div>
      )}
      {!loading && !trace && (
        <EmptyState title="先提一个知识库问题" body="结果会在上方优先展示，召回、RRF、rerank 和闸门过程默认折叠。" />
      )}
    </>
  );
}

function ToolsPage({
  runs,
  capabilities,
  navigate,
  onRefreshRuns,
}: {
  runs: Run[];
  capabilities: CapabilitiesResponse | null;
  navigate: (path: string) => void;
  onRefreshRuns: () => Promise<void>;
}) {
  const [runId, setRunId] = useState(runs[0]?.run_id ?? "");
  const { run, loading, error, refresh } = useRunDetails(runId);
  const [creating, setCreating] = useState(false);

  // SSE 之外的轮询兜底：列表中当前运行未结束时定时同步详情与列表，终态后自动停止。
  // 启停以 runs 列表状态为准——SSE 可能让本地详情先变终态，但下拉标签依赖列表数据。
  const listedRun = runs.find((item) => item.run_id === runId);
  useEffect(() => {
    if (!runId || (listedRun && isTerminal(listedRun.status))) return;
    const timer = window.setInterval(() => {
      void refresh();
      void onRefreshRuns();
    }, RUNS_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [runId, listedRun?.status, refresh, onRefreshRuns]);
  const runAutoSelected = useRef(false);

  useEffect(() => {
    if (!runAutoSelected.current && runs[0]) {
      runAutoSelected.current = true;
      setRunId(runs[0].run_id);
    }
  }, [runs]);

  const createDemo = async () => {
    const scenario = capabilities?.scenarios?.find((item) => item.scenario_id === "browser-expense-submit");
    setCreating(true);
    try {
      const next = await createRun({
        goal: scenario?.goal ?? "演示 Python 计算、浏览器表单和人工批准的工具调用。",
        preset: "plan_execute",
        planner_mode: "demo",
        source_mode: "replay",
        scenario_id: scenario?.scenario_id,
        request_key: newRequestKey("tools-demo"),
      });
      await onRefreshRuns();
      navigate(`/runs/${next.run_id}`);
    } finally {
      setCreating(false);
    }
  };

  return (
    <>
      <PageHeader title="工具与浏览器" eyebrow="可执行性与隔离">
        <Button variant="default" className="primary-action w-full font-semibold sm:w-auto" onClick={createDemo} disabled={creating}>
          <Play size={14} /> 新建工具任务
        </Button>
        <RunPicker runs={runs} value={runId} onChange={setRunId} />
        <Button variant="outline" className="ghost-action w-full text-muted-foreground sm:w-auto" onClick={refresh} disabled={!runId}>
          <RefreshCw size={14} /> 刷新
        </Button>
      </PageHeader>
      <ApiError message={error} />
      <Panel className="section">
        <div className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
          <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">C</span>
          能力状态
          <span className="sub text-xs font-normal text-muted-foreground">来自 GET /api/capabilities</span>
        </div>
        {capabilities?.tools?.length ? (
          <div className="capability-grid grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {capabilities.tools.map((tool) => (
              <div className="capability-item flex min-w-0 flex-col gap-1.5 rounded-lg border border-border bg-background p-3 text-muted-foreground [&_b]:text-foreground" key={tool.name}>
                <b>{tool.name}</b>
                <span>{tool.effect_type ?? "effect 未声明"}</span>
                <Badge variant="outline" className={`pill h-6 rounded-md font-mono text-xs ${tool.ready ? "ok bg-primary/10 text-primary" : "bad bg-red-400/10 text-red-400"}`}>
                  {tool.ready ? "ready" : tool.status ?? "not ready"}
                </Badge>
              </div>
            ))}
          </div>
        ) : (
          <p className="muted text-xs leading-6 text-muted-foreground">后端尚未返回能力列表。</p>
        )}
      </Panel>
      {loading && <LoadingLine>正在读取工具调用</LoadingLine>}
      {run ? (
        <div className="two-column grid min-w-0 grid-cols-1 items-start gap-4 lg:grid-cols-2">
          <Panel className="section">
            <div className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
              <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">T</span>
              工具调用
              <span className="sub text-xs font-normal text-muted-foreground">从选定运行读取</span>
            </div>
            <ToolCallList run={run} />
          </Panel>
          <Panel className="section">
            <div className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
              <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">B</span>
              浏览器会话
              <span className="sub text-xs font-normal text-muted-foreground">handoff / continue 使用运行接口</span>
            </div>
            <BrowserSessions run={run} onChanged={refresh} />
          </Panel>
        </div>
      ) : (
        <EmptyState
          title="没有可展示的工具调用"
          body="创建演示任务后，本页会展示真实 ToolCall、浏览器会话和回读结果。"
          action={{ label: "创建演示任务", onClick: createDemo, disabled: creating }}
        />
      )}
    </>
  );
}

function ToolCallList({ run }: { run: Run }) {
  const calls = run.tool_calls ?? [];
  if (!calls.length) return <p className="muted text-xs leading-6 text-muted-foreground">暂无工具调用。</p>;
  return (
    <div className="timeline flex min-w-0 flex-col gap-2.5">
      {calls.map((call) => (
        <ToolCallItem key={call.call_key} run={run} call={call} />
      ))}
    </div>
  );
}

function ToolCallItem({ run, call }: { run: Run; call: ToolCall }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const needsReconcile = call.status === "unknown_effect" || call.result?.status === "unknown_effect";

  const resolve = async (resolution: "confirmed" | "not_applied" | "manual_review") => {
    setBusy(true);
    setError("");
    try {
      await reconcileRun(run.run_id, { call_key: call.call_key, resolution });
    } catch (e) {
      setError(e instanceof Error ? e.message : "核对失败");
    } finally {
      setBusy(false);
    }
  };

  return (
    <article className="timeline-item min-w-0 rounded-lg border border-border bg-background p-3.5">
      <div className="timeline-head flex flex-wrap items-start justify-between gap-x-3 gap-y-2 text-muted-foreground [&_b]:min-w-0 [&_b]:text-foreground">
        <b>{call.tool_name}</b>
        <Badge variant="outline" className="pill h-6 rounded-md font-mono text-xs answer bg-secondary text-muted-foreground">{call.status}</Badge>
      </div>
      <pre>{compactJson(call.arguments)}</pre>
      {call.result && <pre>{compactJson(call.result)}</pre>}
      {needsReconcile && (
        <ActionBar className="button-row gap-2.5">
          <Button variant="outline" onClick={() => resolve("confirmed")} disabled={busy}>
            confirmed
          </Button>
          <Button variant="outline" onClick={() => resolve("not_applied")} disabled={busy}>
            not_applied
          </Button>
          <Button variant="outline" onClick={() => resolve("manual_review")} disabled={busy}>
            manual_review
          </Button>
        </ActionBar>
      )}
      <ApiError message={error} />
    </article>
  );
}

function BrowserSessions({ run, onChanged }: { run: Run; onChanged: () => void }) {
  const sessions = run.browser_sessions ?? [];
  const [busyId, setBusyId] = useState("");
  const [error, setError] = useState("");

  const act = async (session: BrowserSession, action: "handoff" | "continue") => {
    setBusyId(session.session_id);
    setError("");
    try {
      if (action === "handoff") await browserHandoff(run.run_id, session.session_id);
      else await browserContinue(run.run_id, session.session_id);
      onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : "浏览器会话操作失败");
    } finally {
      setBusyId("");
    }
  };

  if (!sessions.length) return <p className="muted text-xs leading-6 text-muted-foreground">暂无浏览器会话。</p>;
  return (
    <div className="timeline flex min-w-0 flex-col gap-2.5">
      <ApiError message={error} />
      {sessions.map((session) => (
        <article className="timeline-item min-w-0 rounded-lg border border-border bg-background p-3.5" key={session.session_id}>
          <div className="timeline-head flex flex-wrap items-start justify-between gap-x-3 gap-y-2 text-muted-foreground [&_b]:min-w-0 [&_b]:text-foreground">
            <b>{session.session_id}</b>
            <Badge variant="outline" className="pill h-6 rounded-md font-mono text-xs answer bg-secondary text-muted-foreground">{session.control_state}</Badge>
          </div>
          <p className="muted text-xs leading-6 text-muted-foreground">{session.url ?? "未记录 URL"}</p>
          <ActionBar className="button-row gap-2.5">
            {session.control_state === "agent_control" && (
              <Button variant="outline" onClick={() => act(session, "handoff")} disabled={busyId === session.session_id}>
                人工接管
              </Button>
            )}
            {session.control_state === "manual_control" && (
              <Button variant="outline" onClick={() => act(session, "continue")} disabled={busyId === session.session_id}>
                交回 Agent
              </Button>
            )}
          </ActionBar>
        </article>
      ))}
    </div>
  );
}

function RunDetailPage({ runId, navigate, onRefreshRuns }: { runId: string; navigate: (path: string) => void; onRefreshRuns: () => Promise<void> }) {
  const { run, events, loading, error, streamError, refresh, setRun } = useRunDetails(runId);
  const [actionBusy, setActionBusy] = useState("");
  const [actionError, setActionError] = useState("");
  const [approvalOpen, setApprovalOpen] = useState(false);
  const approvalSectionRef = useRef<HTMLDivElement | null>(null);
  const prevWaitingApproval = useRef(false);

  const pendingApprovalCount = run?.approvals?.filter((item) => item.status === "pending").length ?? 0;
  const waitingApproval = run?.status === "waiting_input" && pendingApprovalCount > 0;

  // 仅在"进入待审批"的边沿自动展开并定位一次；用户之后手动折叠不会被轮询反复弹开。
  useEffect(() => {
    if (waitingApproval && !prevWaitingApproval.current) {
      setApprovalOpen(true);
      requestAnimationFrame(() =>
        approvalSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "center" }),
      );
    }
    prevWaitingApproval.current = waitingApproval;
  }, [waitingApproval]);

  const revealApprovals = () => {
    setApprovalOpen(true);
    requestAnimationFrame(() =>
      approvalSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "center" }),
    );
  };

  const doAction = async (action: "pause" | "resume" | "cancel") => {
    setActionBusy(action);
    setActionError("");
    try {
      const next = await runAction(runId, action);
      setRun(next);
      await onRefreshRuns();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : "操作失败");
    } finally {
      setActionBusy("");
    }
  };

  const canPause = run?.status === "running" || run?.status === "queued";
  const canResume = run?.status === "paused" || run?.status === "interrupted" || run?.status === "waiting_input";
  const canCancel = run && !isTerminal(run.status) && run.status !== "cancelling";

  return (
    <>
      <PageHeader title="运行详情" eyebrow={runId}>
        <Button variant="outline" className="ghost-action w-full text-muted-foreground sm:w-auto" onClick={() => navigate("/tasks")}>
          <History size={14} /> 历史
        </Button>
        <Button variant="outline" className="ghost-action w-full text-muted-foreground sm:w-auto" onClick={refresh}>
          <RefreshCw size={14} /> 刷新
        </Button>
      </PageHeader>
      <ApiError message={error || actionError || streamError} />
      {loading && <LoadingLine>正在读取运行详情</LoadingLine>}
      {run && (
        <>
          <Panel aria-labelledby="run-question-title">
            <h3 id="run-question-title" className="mb-2 text-xs font-medium text-muted-foreground">问题</h3>
            <p className="text-[15px] leading-[1.8] whitespace-pre-wrap">{run.goal}</p>
          </Panel>
          <ResultPanel run={run} />
          <Panel className="section">
            <div className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
              <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">S</span>
              状态与预算
              <span className="sub text-xs font-normal text-muted-foreground">按钮只在当前状态可用时显示</span>
            </div>
            <RunSummaryStrip run={run} />
            {waitingApproval && (
              <button
                type="button"
                onClick={revealApprovals}
                className="mb-3 flex w-full items-start gap-2.5 rounded-lg border border-primary/50 bg-primary/10 px-3.5 py-3 text-left text-sm text-primary transition-colors hover:bg-primary/15"
              >
                <BellRing size={16} className="mt-0.5 shrink-0" />
                <span>
                  有 {pendingApprovalCount} 项工具调用正在等待人工审批，运行已暂停。
                  <span className="font-semibold">点击前往下方「人工审批」面板</span>批准或拒绝后才会继续。
                </span>
              </button>
            )}
            <ActionBar className="button-row gap-2.5">
              {canPause && (
                <Button variant="outline" onClick={() => doAction("pause")} disabled={actionBusy === "pause"}>
                  <Pause size={14} /> 暂停
                </Button>
              )}
              {canResume && !waitingApproval && (
                <Button variant="outline" onClick={() => doAction("resume")} disabled={actionBusy === "resume"}>
                  <RotateCcw size={14} /> 继续
                </Button>
              )}
              {canCancel && (
                <Button variant="outline" onClick={() => doAction("cancel")} disabled={actionBusy === "cancel"}>
                  <Square size={14} /> 取消
                </Button>
              )}
            </ActionBar>
          </Panel>

          <Collapsible title="计划与子 Agent" summary={`${run.plan?.length ?? 0} 个步骤`}>
            <PlanView run={run} />
          </Collapsible>
          <div ref={approvalSectionRef}>
            <Collapsible title="人工审批"
                         summary={`${pendingApprovalCount} 项待审批 · 共 ${run.approvals?.length ?? 0} 个审批`}
                         open={approvalOpen} onOpenChange={setApprovalOpen}>
              <ApprovalList run={run} onChanged={refresh} />
            </Collapsible>
          </div>
          <Collapsible title="工具调用与恢复核对" summary={`${run.tool_calls?.length ?? 0} 次调用`}>
            <ToolCallList run={run} />
          </Collapsible>
          <Collapsible title="Checkpoint 恢复点" summary={`${run.checkpoints?.length ?? 0} 个快照`}>
            <CheckpointList run={run} />
          </Collapsible>
          <Collapsible title="浏览器会话" summary={`${run.browser_sessions?.length ?? 0} 个 session`}>
            <BrowserSessions run={run} onChanged={refresh} />
          </Collapsible>
          <Collapsible title="事件轨迹" summary={`${events.length} 条事件`}>
            <EventTimeline events={events} />
          </Collapsible>
        </>
      )}
      {!loading && !run && !error && <EmptyState title="未找到运行" body="请回到任务页选择一个有效的 run_id。" />}
    </>
  );
}

function PlanView({ run }: { run: Run }) {
  if (!run.plan?.length) return <p className="muted text-xs leading-6 text-muted-foreground">暂无计划步骤。</p>;
  return (
    <div className="plan-list grid gap-2.5">
      {run.plan.map((step) => (
        <article className="plan-step grid min-w-0 grid-cols-1 items-start gap-3 rounded-lg border border-border bg-background p-3 lg:grid-cols-[180px_auto_120px_minmax(0,1fr)] [&_b]:block [&_div_span]:block [&_div_span]:font-mono [&_div_span]:text-xs [&_div_span]:text-muted-foreground" key={step.id}>
          <div>
            <b>{step.id}</b>
            <span>{step.agent_id ?? "coordinator"}</span>
          </div>
          <Badge variant="outline" className="pill h-6 rounded-md font-mono text-xs answer bg-secondary text-muted-foreground">{step.status ?? "unknown"}</Badge>
          <span>{step.tool ?? "无工具"}</span>
          <pre>{compactJson(step.args)}</pre>
        </article>
      ))}
    </div>
  );
}

function ApprovalList({ run, onChanged }: { run: Run; onChanged: () => void }) {
  const approvals = run.approvals ?? [];
  if (!approvals.length) return <p className="muted text-xs leading-6 text-muted-foreground">暂无待处理或历史审批。</p>;
  return (
    <div className="timeline flex min-w-0 flex-col gap-2.5">
      {approvals.map((approval) => (
        <ApprovalItem key={approval.approval_id} approval={approval} onChanged={onChanged} />
      ))}
    </div>
  );
}

function ApprovalItem({ approval, onChanged }: { approval: Approval; onChanged: () => void }) {
  const [editText, setEditText] = useState(compactJson(approval.arguments));
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const isPending = approval.status === "pending" || approval.status === "requested";

  const submit = async (decision: "approve" | "reject" | "edit") => {
    setBusy(decision);
    setError("");
    try {
      let edited_input: Record<string, unknown> | undefined;
      if (decision === "edit") {
        const parsed = JSON.parse(editText) as unknown;
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          throw new Error("编辑参数必须是 JSON 对象");
        }
        edited_input = parsed as Record<string, unknown>;
      }
      await decideApproval(approval.approval_id, {
        decision,
        expected_version: approval.version,
        edited_input,
        note: note.trim() || undefined,
      });
      onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : "审批失败");
    } finally {
      setBusy("");
    }
  };

  return (
    <article className="timeline-item min-w-0 rounded-lg border border-border bg-background p-3.5">
      <div className="timeline-head flex flex-wrap items-start justify-between gap-x-3 gap-y-2 text-muted-foreground [&_b]:min-w-0 [&_b]:text-foreground">
        <b>{approval.tool_name}</b>
        <Badge variant="outline" className="pill h-6 rounded-md font-mono text-xs answer bg-secondary text-muted-foreground">
          v{approval.version} · {approval.status}
        </Badge>
      </div>
      <pre>{compactJson(approval.arguments)}</pre>
      {isPending && (
        <>
          <Field label="编辑参数 JSON" className="field">
            <Textarea value={editText} onChange={(e) => setEditText(e.target.value)} rows={5} />
          </Field>
          <Field label="备注" className="field">
            <Input value={note} onChange={(e) => setNote(e.target.value)} />
          </Field>
          <ActionBar className="button-row gap-2.5">
            <Button variant="outline" onClick={() => submit("approve")} disabled={Boolean(busy)}>
              <CheckCircle2 size={14} /> 批准
            </Button>
            <Button variant="outline" onClick={() => submit("reject")} disabled={Boolean(busy)}>
              <XCircle size={14} /> 拒绝
            </Button>
            <Button variant="outline" onClick={() => submit("edit")} disabled={Boolean(busy)}>
              <ClipboardCheck size={14} /> 提交编辑
            </Button>
          </ActionBar>
        </>
      )}
      <ApiError message={error} />
    </article>
  );
}

function CheckpointList({ run }: { run: Run }) {
  const checkpoints = run.checkpoints ?? [];
  if (!checkpoints.length) return <p className="muted text-xs leading-6 text-muted-foreground">暂无 checkpoint。</p>;
  return (
    <div className="checkpoint-grid grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
      {checkpoints.map((checkpoint) => (
        <div className="checkpoint-item flex min-w-0 flex-col gap-1.5 rounded-lg border border-border bg-background p-3 text-muted-foreground [&_b]:text-foreground" key={checkpoint.id ?? checkpoint.checkpoint_id}>
          <b>{checkpoint.namespace}</b>
          <span>{checkpoint.checkpoint_id ?? checkpoint.id}</span>
          <time>{formatTime(checkpoint.created_at)}</time>
        </div>
      ))}
    </div>
  );
}

function EventTimeline({ events }: { events: RunEvent[] }) {
  if (!events.length) return <p className="muted text-xs leading-6 text-muted-foreground">暂无事件。</p>;
  return (
    <div className="timeline flex min-w-0 flex-col gap-2.5">
      {events.map((event) => (
        <article className="timeline-item min-w-0 rounded-lg border border-border bg-background p-3.5" key={`${event.run_id}-${event.seq}`}>
          <div className="timeline-head flex flex-wrap items-start justify-between gap-x-3 gap-y-2 text-muted-foreground [&_b]:min-w-0 [&_b]:text-foreground">
            <b>
              #{event.seq} {event.type}
            </b>
            <span>{formatTime(event.timestamp)}</span>
          </div>
          {(event.agent_id || event.step_id) && (
            <p className="meta-line mt-2 text-xs text-muted-foreground">
              {event.agent_id ?? "agent 未记录"} · {event.step_id ?? "step 未记录"}
            </p>
          )}
          <pre>{compactJson(event.payload)}</pre>
        </article>
      ))}
    </div>
  );
}

function ExperimentsPage() {
  const [data, setData] = useState<ExperimentPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const load = useCallback(async (run = false) => {
    setLoading(true);
    setError("");
    try {
      setData(run ? await runExperiments() : await getExperiments());
    } catch (e) {
      setError(e instanceof Error ? e.message : "读取实验结果失败");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load(false);
  }, [load]);

  useEffect(() => {
    if (data?.status !== "running") return;
    const timer = window.setTimeout(() => void load(false), 1500);
    return () => window.clearTimeout(timer);
  }, [data, load]);

  return (
    <>
      <PageHeader title="实验对照" eyebrow="改动是否有效">
        <Button variant="default" className="primary-action w-full font-semibold sm:w-auto" onClick={() => load(true)} disabled={loading || data?.status === "running"}>
          <Play size={14} /> 运行实验
        </Button>
      </PageHeader>
      <ApiError message={error} />
      {loading && <LoadingLine>正在读取实验数据</LoadingLine>}
      <Panel className="section">
        <div className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
          <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">E</span>
          原 RAG 评测
          <span className="sub text-xs font-normal text-muted-foreground">保留原 EvalPanel</span>
        </div>
        <EvalPanel />
      </Panel>
      <Panel className="section">
        <div className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
          <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">A</span>
          Agent 实验结果
          <span className="sub text-xs font-normal text-muted-foreground">只展示后端返回的实际指标</span>
        </div>
        {data ? <ExperimentData data={data} /> : <p className="muted text-xs leading-6 text-muted-foreground">后端尚未返回实验数据。</p>}
      </Panel>
    </>
  );
}

function ExperimentData({ data }: { data: ExperimentPayload }) {
  const rag = data.rag as Record<string, unknown> | undefined;
  const rows = (data.scenarios ?? []) as { run_id: string; goal: string; preset: string; status: string; evidence_count: number }[];
  return (
    <div>
      <p className="muted text-xs leading-6 text-muted-foreground">{data.status === "running" ? "实验运行中，结果自动更新。" : data.status === "empty" ? "运行一次实验，生成可核验的对照结果。" : `实验状态：${String(data.status ?? "已返回")}`}</p>
      <p className="muted text-xs leading-6 text-muted-foreground">{String(data.validity ?? "")}</p>
      {typeof data.experiment_id === "string" && <a className="text-action text-primary underline-offset-4 hover:underline"
        href={`/api/experiments/${encodeURIComponent(data.experiment_id)}/export`}>下载实验报告（JSON）</a>}
      {rag?.case_count ? <div className="run-summary-strip my-3 flex flex-wrap gap-4 text-xs text-muted-foreground">
        <span>评测题数 <b>{String(rag.case_count)}</b></span>
        <span>MRR <b>{Number(rag.mrr ?? 0).toFixed(3)}</b></span>
        <span>闸门正确率 <b>{(Number(rag.gate_accuracy ?? 0) * 100).toFixed(1)}%</b></span>
        <span>要点覆盖 <b>{(Number(rag.avg_keypoint_coverage ?? 0) * 100).toFixed(1)}%</b></span>
      </div> : null}
      {rows.length > 0 && <div className="record-list flex flex-col gap-2.5">{rows.map((row) => <a className="record-item flex min-w-0 flex-col gap-1.5 rounded-lg border border-border bg-background p-3 text-muted-foreground [&_b]:text-foreground [&_p]:text-xs [&_p]:text-muted-foreground" key={row.run_id} href={`/runs/${row.run_id}`}><b>{row.preset} · {STATUS_LABEL[row.status as RunStatus] ?? row.status}</b><span>{row.goal}</span><small>{row.evidence_count} 条证据</small></a>)}</div>}
      <Collapsible title="完整指标与逐题归因" summary="原 RAG 指标、策略差异和输入指纹"><pre>{compactJson(data)}</pre></Collapsible>
    </div>
  );
}

function DemoExpensePage() {
  const defaultKey = useMemo(() => newRequestKey("expense"), []);
  const [submissionKey, setSubmissionKey] = useState(defaultKey);
  const [project, setProject] = useState("");
  const [city, setCity] = useState("");
  const [amount, setAmount] = useState("");
  const [reason, setReason] = useState("");
  const [records, setRecords] = useState<ExpenseRecord[]>([]);
  const [success, setSuccess] = useState<ExpenseRecord | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    try {
      setRecords(await listExpenses());
    } catch (e) {
      setError(e instanceof Error ? e.message : "读取申请记录失败");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const projectValue = String(form.get("project") ?? "").trim();
    const cityValue = String(form.get("city") ?? "").trim();
    const reasonValue = String(form.get("reason") ?? "").trim();
    const submissionKey = String(form.get("submission_key") ?? "").trim();
    const amountFen = yuanToFen(String(form.get("amount_yuan") ?? ""));
    if (!projectValue || !cityValue || !reasonValue || !submissionKey || amountFen == null) {
      setError("请完整填写项目、城市、金额、事由和申请识别码；金额最多两位小数。");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const record = await createExpense({
        project: projectValue,
        city: cityValue,
        amount_fen: amountFen,
        reason: reasonValue,
        submission_key: submissionKey,
      });
      setSuccess(record);
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "提交申请失败");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="expense-page min-h-screen bg-background px-4 pt-7 pb-[60px]">
      <section className="expense-shell mx-auto w-full max-w-[840px]">
        <div className="expense-head mb-5 flex flex-col justify-between gap-4 sm:flex-row sm:items-center [&_h1]:mt-0.5 [&_h1]:text-[26px] [&_h1]:font-semibold [&_a]:text-primary">
          <div>
            <p className="eyebrow font-mono text-xs text-primary uppercase [overflow-wrap:anywhere]">Agent 浏览器操作演示</p>
            <h1>差旅申请</h1>
            <p className="expense-description mt-1.5 text-sm text-muted-foreground">虚构差旅表单，用于演示自动填写、提交与回读。</p>
          </div>
          <a href="/tasks">返回工作台</a>
        </div>
        {success && (
          <Alert className="success-box mb-4 flex items-start gap-2 border-primary/50 bg-primary/10 px-3.5 py-3 text-sm text-primary" data-record-id={getRecordId(success)}
            data-submission-key={success.submission_key}>
            <CheckCircle2 size={16} />
            申请已提交，申请编号：<b>{getRecordId(success)}</b>
          </Alert>
        )}
        <ApiError message={error} />
        <form className="expense-form mb-4 grid grid-cols-1 gap-3.5 rounded-lg border border-border bg-card p-[18px] sm:grid-cols-2 [&_button]:justify-self-start" onSubmit={submit}>
          <Field label="项目" className="field">
            <Input aria-label="项目" name="project" value={project} onChange={(e) => setProject(e.target.value)} autoComplete="off" />
          </Field>
          <Field label="城市" className="field">
            <Input aria-label="城市" name="city" value={city} onChange={(e) => setCity(e.target.value)} autoComplete="off" />
          </Field>
          <Field label="金额（元）" className="field">
            <Input
              name="amount_yuan"
              aria-label="金额（元）"
              inputMode="decimal"
              value={amount}
              onChange={(e) => setAmount(e.target.value)}
              placeholder="例如 1280.50"
            />
          </Field>
          <Field label="事由" className="field wide col-span-full">
            <Textarea aria-label="事由" name="reason" value={reason} onChange={(e) => setReason(e.target.value)} rows={4} />
          </Field>
          <Field label="申请识别码" className="field wide col-span-full">
            <Input aria-label="申请识别码" name="submission_key" value={submissionKey}
              onChange={(e) => setSubmissionKey(e.target.value)} autoComplete="off" />
          </Field>
          <Button variant="default" className="primary-action w-full font-semibold sm:w-auto" type="submit" disabled={loading}>
            {loading ? <Loader2 size={14} className="spin animate-spin motion-reduce:animate-none" /> : <ClipboardCheck size={14} />} 提交申请
          </Button>
        </form>
        <Panel className="section">
          <div className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
            <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">R</span>
            已提交记录
            <span className="sub text-xs font-normal text-muted-foreground">刷新页面后仍可查看申请记录</span>
          </div>
          {records.length ? (
            <div className="record-list flex flex-col gap-2.5">
              {records.map((record) => (
                <article className="record-item flex min-w-0 flex-col gap-1.5 rounded-lg border border-border bg-background p-3 text-muted-foreground [&_b]:text-foreground [&_p]:text-xs [&_p]:text-muted-foreground" data-record-id={getRecordId(record)}
                  data-submission-key={record.submission_key} key={getRecordId(record)}>
                  <b>{getRecordId(record)}</b>
                  <span>
                    {record.project} · {record.city} · {(record.amount_fen / 100).toFixed(2)} 元
                  </span>
                  <p>{record.reason}</p>
                </article>
              ))}
            </div>
          ) : (
            <p className="muted text-xs leading-6 text-muted-foreground">暂无提交记录。</p>
          )}
        </Panel>
      </section>
    </main>
  );
}

export default function App() {
  const [path, setPath] = useState(() => window.location.pathname || "/tasks");
  const [meta, setMeta] = useState<Meta | null>(null);
  const [capabilities, setCapabilities] = useState<CapabilitiesResponse | null>(null);
  const [capsReady, setCapsReady] = useState(false);
  const [runs, setRuns] = useState<Run[]>([]);
  const [bootError, setBootError] = useState("");
  const runsRequest = useRef<Promise<Run[] | null> | null>(null);

  const navigate = useCallback((nextPath: string) => {
    window.history.pushState({}, "", nextPath);
    setPath(nextPath);
  }, []);

  const loadRuns = useCallback((): Promise<Run[] | null> => {
    if (runsRequest.current) return runsRequest.current;
    const request = (async () => {
      try {
        const latest = await listRuns();
        setRuns(latest);
        setBootError("");
        return latest;
      } catch (e) {
        setBootError(e instanceof Error ? e.message : "读取运行列表失败");
        return null;
      } finally {
        runsRequest.current = null;
      }
    })();
    runsRequest.current = request;
    return request;
  }, []);

  const refreshRuns = useCallback(async () => {
    await loadRuns();
  }, [loadRuns]);

  useEffect(() => {
    const onPop = () => setPath(window.location.pathname || "/tasks");
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    if (path === "/") navigate("/tasks");
  }, [navigate, path]);

  useEffect(() => {
    getMeta().then(setMeta).catch(() => undefined);
    getCapabilities().then(setCapabilities).catch(() => undefined).finally(() => setCapsReady(true));
    void refreshRuns();
  }, [refreshRuns]);

  useEffect(() => {
    if (path !== "/tasks") return;
    let disposed = false;
    let timer: number | undefined;
    const load = async () => {
      window.clearTimeout(timer);
      const latest = await loadRuns();
      if (disposed) return;
      window.clearTimeout(timer);
      if (!latest || latest.some((run) => ACTIVE_RUN_STATUSES.includes(run.status))) {
        timer = window.setTimeout(() => void load(), RUNS_REFRESH_MS);
      }
    };
    const onFocus = () => void load();
    void load();
    window.addEventListener("focus", onFocus);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      window.removeEventListener("focus", onFocus);
    };
  }, [path, loadRuns]);

  if (path === "/demo/expense") {
    return <DemoExpensePage />;
  }

  const runMatch = /^\/runs\/([^/]+)$/.exec(path);
  const activePath = runMatch ? "/runs" : path;

  return (
    <div>
      <header className="app-header flex flex-col justify-between gap-4 border-b border-border bg-[#0b1016] px-4 py-5 sm:px-8 lg:flex-row lg:items-center">
        <div className="brand [&_h1]:text-xl [&_h1]:font-semibold [&_p]:mt-1 [&_p]:text-xs [&_p]:text-muted-foreground">
          <h1>
            知源 KnowSource
            <span className="en ml-2 inline-block text-sm font-normal text-muted-foreground">Agent 研究工作台</span>
          </h1>
          <p>运行可恢复 · 证据可追溯 · 工具可核对</p>
        </div>
        <div className="header-badges flex flex-wrap items-center gap-2.5">
          {meta && (
            <Badge variant="outline" className="offline-badge h-auto gap-1.5 rounded-full border-border bg-card px-3.5 py-1.5 font-mono text-xs text-primary">
              <Database size={13} />
              {meta.documents.length} 文档 · {meta.parent_count} 父块 / {meta.child_count} 子块
            </Badge>
          )}
          {meta && <EngineBadge meta={meta} />}
        </div>
      </header>
      <nav className="app-nav sticky top-0 z-20 flex items-center gap-1.5 overflow-x-auto border-b border-border bg-background/95 px-4 py-2.5 backdrop-blur sm:px-8" aria-label="主导航">
        {NAV.map((item) => {
          const Icon = item.icon;
          const active = activePath === item.path;
          return (
            <Button variant="ghost" key={item.path} aria-current={active ? "page" : undefined} className={active ? "border-primary/40 bg-primary/10 text-primary" : "text-muted-foreground"} onClick={() => navigate(item.path)}>
              <Icon size={15} /> {item.label}
            </Button>
          );
        })}
        <Button variant="ghost" aria-current={activePath === "/runs" ? "page" : undefined} className={activePath === "/runs" ? "border-primary/40 bg-primary/10 text-primary" : "text-muted-foreground"} onClick={() => navigate(runs[0] ? `/runs/${runs[0].run_id}` : "/tasks")}>
          <Activity size={15} /> 运行
        </Button>
        <Button asChild variant="ghost" className="text-muted-foreground">
          <a href="/demo/expense"><TerminalSquare size={15} /> 本地目标页</a>
        </Button>
      </nav>
      <main className="container mx-auto w-full max-w-[1220px] px-4 pt-6 pb-16 sm:px-8" id="main-content">
        <ApiError message={bootError} />
        {runMatch ? (
          <RunDetailPage runId={decodeURIComponent(runMatch[1])} navigate={navigate} onRefreshRuns={refreshRuns} />
        ) : path === "/knowledge" ? (
          <KnowledgePage meta={meta} />
        ) : path === "/tools" ? (
          <ToolsPage runs={runs} capabilities={capabilities} navigate={navigate} onRefreshRuns={refreshRuns} />
        ) : path === "/experiments" ? (
          <ExperimentsPage />
        ) : (
          <TasksPage runs={runs} capabilities={capabilities} capsReady={capsReady} navigate={navigate} onRefreshRuns={refreshRuns} />
        )}
      </main>
    </div>
  );
}
