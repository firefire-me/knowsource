// 与后端 RAGTrace.to_dict() 对齐的响应类型
export interface RouteHit {
  chunk_id: string;
  score: number;
}

export interface RerankedItem {
  chunk_id: string;
  score: number;
}

export interface Citation {
  index: number;
  parent_id: string;
  heading_path: string;
  evidence: string;
}

export interface RAGTrace {
  question: string;
  intent: string;
  retrieval_mode: string;
  added_terms: string[];
  prf_terms: string[];
  route_hits: Record<string, RouteHit[]>;
  rrf_ranking: [string, number][];
  reranked: RerankedItem[];
  top_score: number;
  threshold: number;
  rejected: boolean;
  reject_reason: string;
  answer_text: string;
  citations: Citation[];
  guardrail_reason: string;
  missing_claims: string[];
  latency_ms: number;
  embedder_mode: string;
  generator_mode: string;
  fallback_reason: string;
}

export interface EvalRow {
  id: string;
  question: string;
  category: string;
  should_answer: boolean;
  rejected: boolean;
  top_score: number;
  guardrail_reason: string;
  correct: boolean;
}

export interface EvalResult {
  threshold: number;
  total: number;
  correct: number;
  accuracy: number;
  hallucination_pass: number;
  over_conservative: number;
  rows: EvalRow[];
}

export interface EngineInfo {
  embedder_mode: string;
  generator_mode: string;
  siliconflow: { enabled: boolean; model: string; key_masked: string };
  chat: { enabled: boolean; provider: string; model: string; key_masked: string };
}

export interface Meta {
  modes: string[];
  threshold: number;
  documents: { doc_id: string; title: string }[];
  parent_count: number;
  child_count: number;
  engine: EngineInfo;
}

export type RunPreset = "workflow" | "react" | "plan_execute" | "multi_agent";
export type PlannerMode = "demo" | "llm";
export type SourceMode = "replay" | "live";
export type RunStatus =
  | "queued"
  | "running"
  | "paused"
  | "waiting_input"
  | "interrupted"
  | "cancelling"
  | "completed"
  | "failed"
  | "cancelled";

export interface BudgetUsage {
  model_steps: number;
  tool_calls: number;
  search_rounds: number;
  tokens: number;
  active_seconds: number;
}

export interface Budget {
  max_model_steps?: number;
  max_tool_calls?: number;
  max_search_rounds?: number;
  max_tokens?: number;
  max_active_seconds?: number;
  used?: Partial<BudgetUsage>;
  [key: string]: unknown;
}

export interface Evidence {
  evidence_id: string;
  source_type: "local" | "web" | "browser" | "calculation" | string;
  locator: string;
  quote: string;
  content_hash?: string;
  retrieved_at?: string;
  snapshot_id?: string;
  metadata?: Record<string, unknown>;
}

export interface Artifact {
  artifact_id: string;
  relative_path?: string;
  content_hash?: string;
  size?: number;
  kind?: string;
  filename?: string;
  metadata?: Record<string, unknown>;
}

export interface RunResult {
  answer_text?: string;
  citations?: Evidence[];
  artifacts?: Artifact[];
  summary?: string;
  trace?: RAGTrace;
  [key: string]: unknown;
}

export interface RunError {
  code?: string;
  message?: string;
  [key: string]: unknown;
}

export interface PlanStep {
  id: string;
  tool?: string;
  args?: Record<string, unknown>;
  status?: string;
  agent_id?: string;
  depends_on?: string[];
  [key: string]: unknown;
}

export interface ToolCall {
  call_key: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  status: string;
  result?: {
    status?: string;
    output?: Record<string, unknown>;
    evidence?: Evidence[];
    artifact_ids?: string[];
    error?: RunError & { retryable?: boolean };
    [key: string]: unknown;
  };
  step_id?: string;
  effect_type?: string;
  [key: string]: unknown;
}

export interface Approval {
  approval_id: string;
  run_id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  status: string;
  version: number;
  plan_revision?: number;
  input_hash?: string;
  expires_at?: string;
  decision?: "approve" | "reject" | "edit";
  edited_input?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface Checkpoint {
  id: string;
  checkpoint_id?: string;
  namespace: string;
  created_at: string;
  [key: string]: unknown;
}

export interface BrowserSession {
  session_id: string;
  control_state: "agent_control" | "manual_control" | "needs_observe" | "closed" | string;
  observation_id?: string;
  url?: string;
  [key: string]: unknown;
}

export interface RunEvent {
  run_id: string;
  seq: number;
  event_id?: string;
  step_id?: string;
  agent_id?: string;
  type: string;
  payload: Record<string, unknown>;
  timestamp: string;
}

export interface Run {
  run_id: string;
  thread_id?: string;
  request_key?: string;
  goal: string;
  preset: RunPreset;
  planner_mode: PlannerMode;
  source_mode: SourceMode;
  scenario_id?: string;
  status: RunStatus;
  version?: number;
  plan_revision?: number;
  plan?: PlanStep[];
  budget?: Budget;
  result?: RunResult | null;
  error?: RunError | null;
  evidence?: Evidence[];
  tool_calls?: ToolCall[];
  approvals?: Approval[];
  checkpoints?: Checkpoint[];
  browser_sessions?: BrowserSession[];
  created_at?: string;
  updated_at?: string;
  [key: string]: unknown;
}

export interface ToolCapability {
  name: string;
  ready: boolean;
  status?: string;
  effect_type?: string;
}

export interface Scenario {
  scenario_id: string;
  title: string;
  goal: string;
  preset?: RunPreset;
  [key: string]: unknown;
}

export interface CapabilitiesResponse {
  tools: ToolCapability[];
  planner: { demo: boolean; llm: boolean };
  source_modes?: { replay: boolean; live: boolean };
  presets: RunPreset[];
  scenarios: Scenario[];
  budgets?: Budget;
  browser_base_url?: string;
}

export interface CreateRunRequest {
  goal: string;
  preset: RunPreset;
  planner_mode: PlannerMode;
  source_mode: SourceMode;
  scenario_id?: string;
  request_key: string;
  budget?: Budget;
}

export interface ApprovalDecisionRequest {
  decision: "approve" | "reject" | "edit";
  expected_version: number;
  edited_input?: Record<string, unknown>;
  note?: string;
}

export interface ReconcileRequest {
  call_key: string;
  resolution: "confirmed" | "not_applied" | "manual_review";
}

export interface ExperimentPayload {
  rag?: EvalResult | Record<string, unknown>;
  scenarios?: unknown[];
  comparisons?: unknown[];
  [key: string]: unknown;
}

export interface ExpenseRecord {
  expense_id?: string;
  id?: string;
  record_id?: string;
  application_id?: string;
  project: string;
  city: string;
  amount_fen: number;
  reason: string;
  submission_key?: string;
  created_at?: string;
  [key: string]: unknown;
}
