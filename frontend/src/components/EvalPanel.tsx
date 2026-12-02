import { Button } from "@/components/ui/button";
import { Alert } from "@/components/ui/alert";
import Panel from "@/components/Panel";
import { Badge } from "@/components/ui/badge";
import { Table, TableHeader, TableRow, TableHead, TableBody, TableCell } from "@/components/ui/table";
import { useState } from "react";
import { Play } from "lucide-react";
import { runEval } from "../api";
import type { EvalResult } from "../types";

export default function EvalPanel() {
  const [data, setData] = useState<EvalResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleRun = async () => {
    setLoading(true);
    setError("");
    try {
      setData(await runEval());
    } catch (e) {
      setError(e instanceof Error ? e.message : "评测运行失败");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="mb-[18px] flex flex-col items-start justify-between gap-3 sm:flex-row sm:items-center">
        <p className="text-sm text-muted-foreground">
          在 18 条离线用例（15 应答 + 3 拒答）上核验闸门判定，全程确定性、断网可复现。
        </p>
        <Button variant="outline" onClick={handleRun} disabled={loading}>
          <Play size={13} /> {loading ? "运行中…" : "运行评测"}
        </Button>
      </div>

      {error && <Alert className="error-box mb-4 flex items-start gap-2 border-red-400/35 bg-red-400/10 px-3.5 py-3 text-sm text-red-400">{error}</Alert>}
      {loading && <div className="loading mb-4 flex items-center gap-2 py-3 text-sm text-muted-foreground">正在逐条跑检索与闸门判定…</div>}

      {data && (
        <>
          <div className="eval-summary mb-[18px] grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="stat-card rounded-lg border border-border bg-card p-4">
              <div className="stat-label mb-2 text-xs text-muted-foreground">闸门判定准确率</div>
              <div className="stat-value font-mono text-[26px] font-bold good text-primary">{(data.accuracy * 100).toFixed(1)}%</div>
            </div>
            <div className="stat-card rounded-lg border border-border bg-card p-4">
              <div className="stat-label mb-2 text-xs text-muted-foreground">正确 / 总数</div>
              <div className="stat-value font-mono text-[26px] font-bold">
                {data.correct}
                <span className="text-base text-muted-foreground"> / {data.total}</span>
              </div>
            </div>
            <div className="stat-card rounded-lg border border-border bg-card p-4">
              <div className="stat-label mb-2 text-xs text-muted-foreground">幻觉放行（最严重）</div>
              <div className={`stat-value font-mono text-[26px] font-bold ${data.hallucination_pass ? "text-amber-400" : ""}`}>
                {data.hallucination_pass}
              </div>
            </div>
            <div className="stat-card rounded-lg border border-border bg-card p-4">
              <div className="stat-label mb-2 text-xs text-muted-foreground">过度保守（有据却拒答）</div>
              <div className={`stat-value font-mono text-[26px] font-bold ${data.over_conservative ? "text-amber-400" : ""}`}>
                {data.over_conservative}
              </div>
            </div>
          </div>

          <Panel className="section px-4 py-2 sm:px-4 sm:py-2">
            <Table className="eval-table min-w-[700px] text-xs">
              <TableHeader>
                <TableRow>
                  <TableHead className="w-[60px]">判定</TableHead>
                  <TableHead className="w-20">类别</TableHead>
                  <TableHead>题目</TableHead>
                  <TableHead className="w-[100px]">top1 分数</TableHead>
                  <TableHead className="w-[150px]">闸门原因</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data.rows.map((row) => (
                  <TableRow key={row.id}>
                    <TableCell>
                      <Badge variant="outline" className={`pill h-6 rounded-md font-mono text-xs ${row.correct ? "ok bg-primary/10 text-primary" : "bad bg-red-400/10 text-red-400"}`}>
                        {row.correct ? "✓ 正确" : "✗ 错误"}
                      </Badge>
                    </TableCell>
                    <TableCell>
                      <Badge variant="outline" className={`pill h-6 rounded-md font-mono text-xs ${row.should_answer ? "answer bg-secondary text-muted-foreground" : "reject bg-amber-400/10 text-amber-400"}`}>
                        {row.should_answer ? "应答題" : "拒答题"}
                      </Badge>
                    </TableCell>
                    <TableCell className="question max-w-[360px] whitespace-normal text-foreground">{row.question}</TableCell>
                    <TableCell className="font-mono">{row.top_score.toFixed(4)}</TableCell>
                    <TableCell className="font-mono text-xs">
                      {row.guardrail_reason}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </Panel>
        </>
      )}
    </div>
  );
}
