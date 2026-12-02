import Panel from "@/components/Panel";
import { Badge } from "@/components/ui/badge";
import { Filter, GitMerge, ListOrdered, ShieldCheck } from "lucide-react";
import type { RAGTrace } from "../types";

const ROUTE_LABEL: Record<string, string> = {
  bm25: "BM25 关键词",
  vector: "向量语义",
  structure: "标题结构",
};

export default function RetrievalFunnel({ trace }: { trace: RAGTrace }) {
  const isHybrid = trace.retrieval_mode === "hybrid";
  // hybrid 汇总三路；单路模式只有所选路线进入下游，其余路线仅作对照展示
  const activeRouteCount = isHybrid
    ? Object.values(trace.route_hits).reduce((sum, hits) => sum + hits.length, 0)
    : (trace.route_hits[trace.retrieval_mode]?.length ?? 0);

  // 阈值线与分数条共用同一标尺，拒答时阈值可能高于最高分，需一并纳入标尺
  const maxScore = Math.max(
    trace.threshold,
    ...trace.reranked.map((r) => r.score),
  );
  const scale = maxScore * 1.15;
  const thresholdPct = (trace.threshold / scale) * 100;

  return (
    <>
      {/* 第一步：查询理解 */}
      <Panel className="section">
        <h3 className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
          <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">1</span>
          查询理解
          <span className="sub text-xs font-normal text-muted-foreground">中文分词 · 同义词扩展 · 意图分类 · PRF</span>
        </h3>
        <div className="kv-inline mb-3 flex flex-wrap gap-5 text-xs text-muted-foreground [&_b]:font-mono [&_b]:font-bold [&_b]:text-foreground">
          <span>
            识别意图：<b>{trace.intent === "fact" ? "事实型 fact" : trace.intent}</b>
          </span>
          <span>
            耗时：<b>{trace.latency_ms} ms</b>
          </span>
        </div>
        <div className="mb-2.5">
          <div className="sub mb-1.5 text-xs font-normal text-muted-foreground">
            同义词扩展（{trace.added_terms.length}）
          </div>
          <div className="term-tags flex flex-wrap gap-1.5">
            {trace.added_terms.length ? (
              trace.added_terms.map((t) => <Badge variant="outline" className="tag h-auto rounded-md border-border bg-secondary px-2 py-1 font-mono text-xs text-muted-foreground" key={t}>{t}</Badge>)
            ) : (
              <Badge variant="outline" className="tag h-auto rounded-md border-border bg-secondary px-2 py-1 font-mono text-xs text-muted-foreground">无</Badge>
            )}
          </div>
        </div>
        <div>
          <div className="sub mb-1.5 text-xs font-normal text-muted-foreground">
            PRF 伪相关反馈词（仅用于召回，不参与相关性判定）
          </div>
          <div className="term-tags flex flex-wrap gap-1.5">
            {trace.prf_terms.length ? (
              trace.prf_terms.map((t) => (
                <Badge variant="outline" className="tag h-auto rounded-md border-border bg-secondary px-2 py-1 font-mono text-xs text-muted-foreground prf border-amber-400/35 text-amber-400" key={t}>{t}</Badge>
              ))
            ) : (
              <Badge variant="outline" className="tag h-auto rounded-md border-border bg-secondary px-2 py-1 font-mono text-xs text-muted-foreground">无</Badge>
            )}
          </div>
        </div>
      </Panel>

      {/* 第二步：检索漏斗 */}
      <Panel className="section">
        <h3 className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
          <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">2</span>
          混合检索漏斗
          <span className="sub text-xs font-normal text-muted-foreground">三路独立召回 → RRF 排名融合 → rerank 精排</span>
        </h3>

        <div className="mb-4">
          <div className="sub mb-2 text-xs font-normal text-muted-foreground">
            分路召回（每路 TopN）
            {!isHybrid && ` · 当前单路模式，仅 ${ROUTE_LABEL[trace.retrieval_mode] ?? trace.retrieval_mode} 进入下游，其余为对照`}
          </div>
          <div className="kv-inline flex flex-wrap gap-5 text-xs text-muted-foreground [&_b]:font-mono [&_b]:font-bold [&_b]:text-foreground">
            {Object.entries(trace.route_hits).map(([route, hits]) => (
              <span
                key={route}
                className={!isHybrid && route !== trace.retrieval_mode ? "opacity-50" : undefined}
              >
                {ROUTE_LABEL[route] ?? route}：<b>{hits.length}</b>
              </span>
            ))}
          </div>
        </div>

        <div className="funnel grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
          <div className="funnel-stage relative min-w-0 rounded-lg border border-border bg-secondary p-3">
            <div className="stage-name mb-1.5 flex items-center gap-1.5 text-xs text-muted-foreground">
              <Filter size={13} />
              {isHybrid ? "三路召回合计" : `单路召回 · ${trace.retrieval_mode}`}
            </div>
            <div>
              <span className="stage-num font-mono text-[22px] font-bold">{activeRouteCount}</span>
              <span className="stage-unit ml-1 text-xs text-muted-foreground">{isHybrid ? "条（含重复）" : "条候选"}</span>
            </div>
          </div>
          <div className="funnel-stage relative min-w-0 rounded-lg border border-border bg-secondary p-3">
            <div className="stage-name mb-1.5 flex items-center gap-1.5 text-xs text-muted-foreground">
              <GitMerge size={13} />
              {isHybrid ? "RRF 融合去重" : "RRF 融合（单路跳过）"}
            </div>
            {isHybrid ? (
              <div>
                <span className="stage-num font-mono text-[22px] font-bold">{trace.rrf_ranking.length}</span>
                <span className="stage-unit ml-1 text-xs text-muted-foreground">个候选</span>
              </div>
            ) : (
              <div className="stage-num font-mono text-base font-bold text-muted-foreground">
                直连精排
              </div>
            )}
          </div>
          <div className="funnel-stage relative min-w-0 rounded-lg border border-border bg-secondary p-3">
            <div className="stage-name mb-1.5 flex items-center gap-1.5 text-xs text-muted-foreground">
              <ListOrdered size={13} /> rerank 精排
            </div>
            <div>
              <span className="stage-num font-mono text-[22px] font-bold">{trace.reranked.length}</span>
              <span className="stage-unit ml-1 text-xs text-muted-foreground">个 Top-K</span>
            </div>
          </div>
          <div className="funnel-stage relative min-w-0 rounded-lg border border-border bg-secondary p-3">
            <div className="stage-name mb-1.5 flex items-center gap-1.5 text-xs text-muted-foreground">
              <ShieldCheck size={13} /> 阈值闸门
            </div>
            <div className={`stage-num font-mono text-[22px] font-bold ${trace.rejected ? "text-amber-400" : "text-primary"}`}>
              {trace.rejected ? "拒答" : "通过"}
            </div>
          </div>
        </div>
      </Panel>

      {/* 第三步：rerank 分数分布与阈值线 */}
      <Panel className="section">
        <h3 className="section-title mb-3.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-semibold">
          <span className="step-no inline-flex size-[22px] shrink-0 items-center justify-center rounded-md bg-primary/10 font-mono text-xs text-primary">3</span>
          rerank 分数分布
          <span className="sub text-xs font-normal text-muted-foreground">橙色竖线为拒答阈值，红线表示低于阈值</span>
        </h3>
        <div className="rerank-list flex flex-col gap-2">
          {trace.reranked.map((item) => {
            const below = item.score < trace.threshold;
            return (
              <div className="rerank-row grid grid-cols-1 items-center gap-1.5 lg:grid-cols-[220px_minmax(0,1fr)_64px] lg:gap-3" key={item.chunk_id}>
                <div className="chunk-id truncate font-mono text-xs text-muted-foreground" title={item.chunk_id}>{item.chunk_id}</div>
                <div className="bar-track relative h-[22px] rounded-md bg-secondary">
                  <div
                    className={`bar-fill h-full rounded-md bg-gradient-to-r from-emerald-400/55 to-primary ${below ? "below from-red-400/40 to-red-400" : ""}`}
                    style={{ width: `${(item.score / scale) * 100}%` }}
                  />
                  <div
                    className="threshold-marker absolute -top-1 -bottom-1 w-0.5 bg-amber-400"
                    style={{ left: `${thresholdPct}%` }}
                    data-th={trace.threshold}
                  />
                </div>
                <div className="score text-right font-mono text-xs">{item.score.toFixed(4)}</div>
              </div>
            );
          })}
        </div>
      </Panel>
    </>
  );
}
