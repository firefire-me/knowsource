import type {
  Approval,
  ApprovalDecisionRequest,
  CapabilitiesResponse,
  CreateRunRequest,
  EvalResult,
  ExpenseRecord,
  ExperimentPayload,
  Meta,
  RAGTrace,
  ReconcileRequest,
  Run,
  RunEvent,
} from "./types";

async function parseBody(resp: Response): Promise<unknown> {
  const text = await resp.text();
  if (!text) return null;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

function readApiMessage(body: unknown, fallback: string): string {
  if (!body || typeof body !== "object") {
    return typeof body === "string" && body ? body : fallback;
  }
  const data = body as Record<string, unknown>;
  const detail = data.detail;
  if (typeof detail === "string") return detail;
  if (detail && typeof detail === "object") {
    const d = detail as Record<string, unknown>;
    const code = typeof d.code === "string" ? d.code : "";
    const message = typeof d.message === "string" ? d.message : "";
    return [code, message].filter(Boolean).join(": ") || fallback;
  }
  const code = typeof data.code === "string" ? data.code : "";
  const message = typeof data.message === "string" ? data.message : "";
  return [code, message].filter(Boolean).join(": ") || fallback;
}

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  const body = await parseBody(resp);
  if (!resp.ok) {
    throw new Error(readApiMessage(body, `请求失败：HTTP ${resp.status}`));
  }
  return body as T;
}

const jsonHeaders = { "Content-Type": "application/json" };

export function ask(question: string, mode: string): Promise<RAGTrace> {
  return request<RAGTrace>("/api/ask", {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify({ question, mode }),
  });
}

export function runEval(): Promise<EvalResult> {
  return request<EvalResult>("/api/eval");
}

export function getMeta(): Promise<Meta> {
  return request<Meta>("/api/meta");
}

export function listRuns(): Promise<Run[]> {
  return request<Run[]>("/api/runs");
}

export function createRun(body: CreateRunRequest): Promise<Run> {
  return request<Run>("/api/runs", {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify(body),
  });
}

export function getRun(runId: string): Promise<Run> {
  return request<Run>(`/api/runs/${encodeURIComponent(runId)}`);
}

export async function getRunEvents(runId: string, after = 0): Promise<RunEvent[]> {
  const events: RunEvent[] = [];
  let cursor = after;
  for (let page = 0; page < 50; page++) {
    const batch = await request<RunEvent[]>(
      `/api/runs/${encodeURIComponent(runId)}/events?after=${cursor}&limit=200`);
    events.push(...batch);
    if (batch.length < 200) break;
    const next = Math.max(...batch.map((event) => event.seq));
    if (next <= cursor) break;
    cursor = next;
  }
  return events;
}

export function runAction(runId: string, action: "pause" | "resume" | "cancel"): Promise<Run> {
  return request<Run>(`/api/runs/${encodeURIComponent(runId)}/${action}`, {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify({}),
  });
}

export function decideApproval(approvalId: string, body: ApprovalDecisionRequest): Promise<Approval> {
  return request<Approval>(`/api/approvals/${encodeURIComponent(approvalId)}`, {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify(body),
  });
}

export function reconcileRun(runId: string, body: ReconcileRequest): Promise<Run> {
  return request<Run>(`/api/runs/${encodeURIComponent(runId)}/reconcile`, {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify(body),
  });
}

export function browserHandoff(runId: string, sessionId: string): Promise<Run["browser_sessions"]> {
  return request<Run["browser_sessions"]>(`/api/runs/${encodeURIComponent(runId)}/browser/handoff`, {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export function browserContinue(runId: string, sessionId: string): Promise<Run["browser_sessions"]> {
  return request<Run["browser_sessions"]>(`/api/runs/${encodeURIComponent(runId)}/browser/continue`, {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export function getCapabilities(): Promise<CapabilitiesResponse> {
  return request<CapabilitiesResponse>("/api/capabilities");
}

export function getExperiments(): Promise<ExperimentPayload> {
  return request<ExperimentPayload>("/api/experiments");
}

export function runExperiments(): Promise<ExperimentPayload> {
  return request<ExperimentPayload>("/api/experiments", {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify({}),
  });
}

function normalizeExpenseList(data: ExpenseRecord[] | { items?: ExpenseRecord[] }): ExpenseRecord[] {
  return Array.isArray(data) ? data : data.items ?? [];
}

export async function listExpenses(): Promise<ExpenseRecord[]> {
  const data = await request<ExpenseRecord[] | { items?: ExpenseRecord[] }>("/api/demo/expenses");
  return normalizeExpenseList(data);
}

export function createExpense(body: {
  project: string;
  city: string;
  amount_fen: number;
  reason: string;
  submission_key: string;
}): Promise<ExpenseRecord> {
  return request<ExpenseRecord>("/api/demo/expenses", {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify(body),
  });
}
