import Panel from "@/components/Panel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useState } from "react";
import { FileText, Quote, ShieldAlert } from "lucide-react";
import type { RAGTrace } from "../types";

const CITE_RE = /\[(\d+)\]/g;

export default function AnswerPanel({ trace }: { trace: RAGTrace }) {
  const [active, setActive] = useState<number | null>(null);

  // 把答案正文按 [n] 角标切片，角标渲染成可点击按钮
  const segments: { type: "text" | "cite"; value: string }[] = [];
  let last = 0;
  for (const match of trace.answer_text.matchAll(CITE_RE)) {
    const idx = match.index ?? 0;
    if (idx > last) segments.push({ type: "text", value: trace.answer_text.slice(last, idx) });
    segments.push({ type: "cite", value: match[1] });
    last = idx + match[0].length;
  }
  if (last < trace.answer_text.length) {
    segments.push({ type: "text", value: trace.answer_text.slice(last) });
  }

  const scrollToCard = (n: number) => {
    setActive(n);
    document.getElementById(`cite-card-${n}`)?.scrollIntoView({
      behavior: "smooth",
      block: "center",
    });
  };

  return (
    <Panel className="section">
      <h3 className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
        <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">{trace.rejected ? "!" : "4"}</span>
        生成与忠实度防护
        <span className="sub text-xs font-normal text-muted-foreground">
          {trace.rejected
            ? `闸门拦截：${trace.reject_reason}`
            : `${trace.generator_mode?.startsWith("llm-") ? "在线模型生成" : "抽取式生成"} · claim 逐条回原文核验`}
        </span>
      </h3>

      <Badge variant="outline" className={`verdict h-auto gap-1.5 rounded-md px-3 py-1 font-semibold ${trace.rejected ? "reject bg-amber-400/10 text-amber-400" : "pass bg-primary/10 text-primary"}`}>
        {trace.rejected ? (
          <>
            <ShieldAlert size={14} /> 安全拒答（{trace.guardrail_reason}）
          </>
        ) : (
          <>
            <FileText size={14} /> 有据回答 · {trace.citations.length} 条引用
          </>
        )}
      </Badge>

      <p className={`answer-text mt-3.5 mb-1.5 text-[15px] leading-[1.9] ${trace.rejected ? "rejected text-amber-400" : ""}`}>
        {segments.map((seg, i) =>
          seg.type === "cite" ? (
            <Button variant="outline" size="xs"
              key={i}
              className={`cite-mark mx-0.5 inline-flex h-5 min-w-5 rounded-md border-transparent bg-primary/10 px-1 align-middle font-mono text-[11px] text-primary ${active === Number(seg.value) ? "border-primary ring-2 ring-primary/20" : ""}`}
              onClick={() => scrollToCard(Number(seg.value))}
              title="点击查看引用原文"
            >
              {seg.value}
            </Button>
          ) : (
            <span key={i}>{seg.value}</span>
          ),
        )}
      </p>

      {trace.missing_claims.length > 0 && (
        <div className="missing-claims mt-2.5 text-xs text-red-400">
          未通过忠实度断言的 claim：{trace.missing_claims.join("、")}
        </div>
      )}

      {trace.citations.length > 0 && (
        <div className="mt-[18px] flex flex-col gap-2.5">
          <div className="sub flex items-center gap-1.5 text-xs font-normal text-muted-foreground">
            <Quote size={13} /> 引用溯源（点击正文角标可定位）
          </div>
          {trace.citations.map((c) => (
            <div
              key={c.index}
              id={`cite-card-${c.index}`}
              className={`cite-card min-w-0 rounded-lg border border-border border-l-[3px] border-l-primary bg-secondary px-3.5 py-3 [overflow-wrap:anywhere] ${active === c.index ? "highlight ring-2 ring-primary" : ""}`}
            >
              <div className="cite-head mb-1.5 flex items-start gap-2">
                <span className="cite-idx inline-flex size-5 shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">{c.index}</span>
                <span className="heading text-xs text-muted-foreground">{c.heading_path}</span>
              </div>
              <div className="evidence text-sm leading-[1.8]">{c.evidence}</div>
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}
