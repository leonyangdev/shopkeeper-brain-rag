"use client";

import { AlertCircle, Search, SlidersHorizontal } from "lucide-react";
import { useEffect, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { describeError, getHealth, retrieve } from "@/lib/api";
import {
  ABLATION_LABELS,
  DEFAULT_ABLATION,
  type AblationSwitches,
  type HealthData,
  type RetrieveData,
  type RetrievedChunk,
} from "@/lib/types";
import { cn, formatDuration } from "@/lib/utils";

const STAGE_LOCKED: Array<keyof AblationSwitches> = [
  "enable_graph_recall",
  "enable_self_correction",
];

export default function DebugPage() {
  const [query, setQuery] = useState("华为擎云 W515X 如何安装内存？");
  const [topK, setTopK] = useState(20);
  const [switches, setSwitches] = useState<AblationSwitches>(DEFAULT_ABLATION);
  const [health, setHealth] = useState<HealthData | null>(null);
  const [result, setResult] = useState<RetrieveData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    getHealth()
      .then((data) => {
        setHealth(data);
        if (data.ablation) setSwitches({ ...DEFAULT_ABLATION, ...data.ablation });
      })
      .catch((cause) => setError(describeError(cause)));
  }, []);

  const toggle = (key: keyof AblationSwitches) => {
    if (STAGE_LOCKED.includes(key)) return;
    setSwitches((current) => ({ ...current, [key]: !current[key] }));
  };

  const run = async () => {
    if (!query.trim() || loading) return;
    setLoading(true);
    setError("");
    try {
      setResult(await retrieve(query.trim(), { topK, ablation: switches }));
    } catch (cause) {
      setError(describeError(cause));
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto w-full max-w-6xl px-4 py-8 sm:px-6 lg:py-10">
        <header className="mb-6">
          <h1 className="text-2xl font-semibold tracking-tight">检索调试</h1>
          <p className="mt-1.5 max-w-2xl text-sm leading-6 text-muted-foreground">
            只执行检索链路，零生成成本。可实时切换消融开关，观察每一路召回与最终排序的变化。
          </p>
        </header>

        <div className="grid gap-5 lg:grid-cols-[340px_1fr]">
          <div className="space-y-4">
            <Card>
              <CardHeader className="p-5">
                <CardTitle className="flex items-center gap-2 text-sm font-medium">
                  <Search className="size-4" />
                  查询
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-3 p-5 pt-0">
                <Textarea
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  rows={3}
                  placeholder="输入要调试的问题"
                />
                <label className="flex items-center justify-between gap-3 text-sm text-muted-foreground">
                  每路召回深度
                  <Input
                    type="number"
                    min={1}
                    max={100}
                    value={topK}
                    onChange={(event) =>
                      setTopK(Number(event.target.value) || 20)
                    }
                    className="w-24"
                  />
                </label>
                <Button
                  className="w-full"
                  onClick={() => void run()}
                  disabled={loading || !query.trim()}
                >
                  {loading ? "检索中…" : "执行检索"}
                </Button>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="p-5">
                <CardTitle className="flex items-center gap-2 text-sm font-medium">
                  <SlidersHorizontal className="size-4" />
                  消融开关
                </CardTitle>
              </CardHeader>
              <CardContent className="p-5 pt-0">
                <div className="divide-y divide-border">
                  {(Object.keys(ABLATION_LABELS) as Array<keyof AblationSwitches>).map(
                    (key) => {
                      const locked = STAGE_LOCKED.includes(key);
                      return (
                        <div
                          key={key}
                          className={cn(
                            "flex items-center justify-between gap-3 py-2.5 text-sm",
                            locked && "opacity-45",
                          )}
                        >
                          <span>{ABLATION_LABELS[key]}</span>
                          <Switch
                            checked={switches[key]}
                            disabled={locked}
                            label={ABLATION_LABELS[key]}
                            onCheckedChange={() => toggle(key)}
                          />
                        </div>
                      );
                    },
                  )}
                </div>
                <p className="pt-3 text-xs leading-5 text-muted-foreground">
                  开启「查询改写」或「HyDE」会调用 LLM，产生少量费用。图谱与自修正分别在阶段 5、6 接入，暂不可用。
                </p>
                {health?.config_fingerprint && (
                  <p className="break-all pt-2 text-[11px] text-muted-foreground">
                    服务端指纹：{health.config_fingerprint}
                  </p>
                )}
              </CardContent>
            </Card>
          </div>

          <div className="space-y-4">
            {error && (
              <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                <AlertCircle className="mt-0.5 size-4 shrink-0" />
                <span className="whitespace-pre-wrap">{error}</span>
              </div>
            )}

            {!result && !error && (
              <div className="flex min-h-64 items-center justify-center rounded-2xl border border-dashed border-border text-sm text-muted-foreground">
                执行一次检索，这里会显示分路召回与最终上下文。
              </div>
            )}

            {result && <ResultPanel result={result} />}
          </div>
        </div>
      </div>
    </div>
  );
}

function ResultPanel({ result }: { result: RetrieveData }) {
  const recallEntries = Object.entries(result.recall);

  return (
    <>
      <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-border bg-card px-4 py-3 text-sm">
        <Badge variant="outline">{formatDuration(result.elapsed_ms)}</Badge>
        <Badge variant="outline">{result.context_count} 条上下文</Badge>
        <Badge variant="outline">{result.ranked_chunk_ids.length} 条候选</Badge>
        <span className="text-xs text-muted-foreground">
          检索式：{result.retrieval_query}
        </span>
        <span className="ml-auto break-all text-[11px] text-muted-foreground">
          {result.config_fingerprint}
        </span>
      </div>

      <Card>
        <CardHeader className="p-5">
          <CardTitle className="text-sm font-medium">分路召回</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3 p-5 pt-0">
          {recallEntries.length === 0 && (
            <p className="text-sm text-muted-foreground">没有启用任何召回路径。</p>
          )}
          {recallEntries.map(([source, chunks]) => (
            <details
              key={source}
              open
              className="rounded-xl border border-border"
            >
              <summary className="flex cursor-pointer items-center gap-2 px-3 py-2 text-sm font-medium">
                {source}
                <Badge variant="secondary">{chunks.length} 条</Badge>
              </summary>
              <div className="space-y-2 border-t border-border p-2">
                {chunks.length === 0 ? (
                  <p className="px-2 py-3 text-sm text-muted-foreground">
                    该路没有命中。
                  </p>
                ) : (
                  chunks.map((chunk) => (
                    <ChunkCard key={`${source}-${chunk.chunk_id}`} chunk={chunk} />
                  ))
                )}
              </div>
            </details>
          ))}
        </CardContent>
      </Card>

      <Card>
        <CardHeader className="p-5">
          <CardTitle className="text-sm font-medium">
            最终送入生成的上下文
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-2 p-5 pt-0">
          {result.contexts.length === 0 ? (
            <p className="text-sm text-muted-foreground">没有上下文，会直接拒答。</p>
          ) : (
            result.contexts.map((chunk) => (
              <ChunkCard key={chunk.chunk_id} chunk={chunk} highlight />
            ))
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader className="p-5">
          <CardTitle className="text-sm font-medium">图谱关系</CardTitle>
        </CardHeader>
        <CardContent className="p-5 pt-0">
          {result.graph_paths.length === 0 ? (
            <p className="text-sm leading-6 text-muted-foreground">
              阶段 4 使用空对象图谱实现，未启用图谱召回。阶段 5 接入 Neo4j 后，这里会展示多跳关系链。
            </p>
          ) : (
            <ul className="space-y-1 text-sm">
              {result.graph_paths.map((path) => (
                <li key={path} className="rounded-lg bg-muted/50 px-2 py-1">
                  {path}
                </li>
              ))}
            </ul>
          )}
        </CardContent>
      </Card>
    </>
  );
}

function ChunkCard({
  chunk,
  highlight = false,
}: {
  chunk: RetrievedChunk;
  highlight?: boolean;
}) {
  return (
    <div
      className={cn(
        "rounded-xl border border-border bg-background px-3 py-2.5",
        highlight && "border-foreground/15 bg-muted/40",
      )}
    >
      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <span className="inline-flex size-5 items-center justify-center rounded-full bg-muted font-semibold text-foreground">
          {chunk.rank}
        </span>
        <Badge variant="outline">{chunk.source}</Badge>
        <span>{chunk.file_name}</span>
        <span>第 {chunk.page_no} 页</span>
        <span className="ml-auto">score {chunk.score.toFixed(4)}</span>
      </div>
      {chunk.heading_path && (
        <p className="mt-1 text-xs text-muted-foreground">{chunk.heading_path}</p>
      )}
      <p className="mt-1 line-clamp-4 whitespace-pre-wrap text-sm leading-6">
        {chunk.text}
      </p>
    </div>
  );
}