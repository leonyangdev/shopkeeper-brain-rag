"use client";

import { AlertCircle, Play, Search, SlidersHorizontal, Square } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import {
  FlowCanvas,
  NODE_META,
  buildFlowGraph,
  visibleGroups,
  type NodeKey,
  type NodeMetric,
} from "@/components/debug/flow-canvas";
import {
  StagePanel,
  type StageData,
} from "@/components/debug/stage-panel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { describeError, getHealth } from "@/lib/api";
import { streamRetrieveTrace, type TraceRequest } from "@/lib/trace-stream";
import {
  ABLATION_LABELS,
  AGENTIC_FIELDS,
  DEFAULT_ABLATION,
  DEFAULT_AGENTIC,
  type AblationSwitches,
  type AgenticParams,
  type AnswerPayload,
  type RetrievalBudget,
  type TraceFrame,
} from "@/lib/types";
import { cn, formatDuration } from "@/lib/utils";

type StageFrame = Extract<TraceFrame, { type: "stage" }>;

// v3：自修正开关此前在 UI 上锁死为 false 并被写进 v2，旧偏好会盖掉
// 服务端配置。换 key 让旧值一次性失效；这也是为什么偏好里只存用户真正
// 能改的字段，而不是整份服务端快照。
const STORAGE_KEY = "shopkeeper:debug-switches:v3";

export default function DebugPage() {
  const [query, setQuery] = useState("华为擎云 W515X 如何安装内存？");
  const [topK, setTopK] = useState(20);
  const [useEvaluationBudget, setUseEvaluationBudget] = useState(false);
  // 下一次实验的参数可以在左边预先编辑。画布和快照始终对应真正送出的请求，
  // 避免切换深度后把旧名次误认为新实验的结果。
  const [submitted, setSubmitted] = useState<TraceRequest | null>(null);
  const [budget, setBudget] = useState<RetrievalBudget>();
  const [switches, setSwitches] = useState<AblationSwitches>(DEFAULT_ABLATION);
  const [agentic, setAgentic] = useState<AgenticParams>(DEFAULT_AGENTIC);
  const [generate, setGenerate] = useState(true);
  const [running, setRunning] = useState(false);
  const [failed, setFailed] = useState(false);
  const [error, setError] = useState("");
  const [doneKeys, setDoneKeys] = useState<NodeKey[]>([]);
  const [metrics, setMetrics] = useState<Partial<Record<NodeKey, NodeMetric>>>({});
  const [stageData, setStageData] = useState<StageData>({ recall: {} });
  const [answerText, setAnswerText] = useState("");
  const [answer, setAnswer] = useState<AnswerPayload | null>(null);
  const [summary, setSummary] = useState<{
    elapsedMs: number;
    contextCount: number;
    fingerprint: string;
    attempts?: number;
    qualityScore?: number;
  } | null>(null);
  const [activeKey, setActiveKey] = useState<NodeKey | null>(null);
  // 当前第几轮检索。自修正开启时同一批节点会重复推送，靠它判断「新一轮」。
  const [attempt, setAttempt] = useState(1);
  const attemptRef = useRef(1);
  const [restored, setRestored] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    // 开关是使用者的调试偏好，存到 localStorage，刷新或重开页面不用重勾。
    // 恢复放在挂载后而不是初始值里：客户端组件仍会先在服务端渲染一次，
    // 初始值读 localStorage 会造成 hydration 不一致。
    // 以 /health 返回的 ablation 为基线，再用本地偏好覆盖。反过来会让
    // 本地旧值盖掉服务端刚打开的开关（例如图谱召回），表现为「后端开了
    // 但调试页请求里仍是 false」。
    const raw = window.localStorage.getItem(STORAGE_KEY);
    let saved: {
      switches?: Partial<AblationSwitches>;
      agentic?: Partial<AgenticParams>;
      generate?: boolean;
    } | null = null;
    if (raw) {
      try {
        saved = JSON.parse(raw);
      } catch {
        // 存储损坏时只用服务端默认值，不让调试页因为一条脏数据打不开。
      }
    }
    getHealth()
      .then((data) => {
        const base = { ...DEFAULT_ABLATION, ...(data.ablation ?? {}) };
        const merged = { ...base, ...(saved?.switches ?? {}) };
        setSwitches(merged);
        // 参数同样以服务端为基线、本地偏好覆盖：这样换了服务端默认阈值后，
        // 没动过参数的页面会跟随新默认值，而不是永远停在旧值。
        setAgentic({
          ...DEFAULT_AGENTIC,
          ...(data.agentic ?? {}),
          ...(saved?.agentic ?? {}),
        });
        if (typeof saved?.generate === "boolean") setGenerate(saved.generate);
      })
      .catch((cause) => setError(describeError(cause)))
      .finally(() => setRestored(true));
  }, []);

  // restored 之前不写回，否则首次挂载会用默认值覆盖使用者上次的选择。
  useEffect(() => {
    if (!restored) return;
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ switches, agentic, generate }),
    );
  }, [restored, switches, agentic, generate]);

  const toggle = (key: keyof AblationSwitches) => {
    setSwitches((current) => ({ ...current, [key]: !current[key] }));
  };

  const updateAgentic = (key: keyof AgenticParams, value: number) => {
    setAgentic((current) => ({ ...current, [key]: value }));
  };

  const depthLabel = useEvaluationBudget ? `评测 top_k ${topK}` : `每路 ${topK}`;

  const handleFrame = (frame: TraceFrame) => {
    if (frame.type === "start") {
      setBudget(frame.retrieval_budget);
      setSummary({ elapsedMs: 0, contextCount: 0, fingerprint: frame.config_fingerprint });
      return;
    }
    if (frame.type === "stage") {
      const key = stageKeyOf(frame);
      // 新一轮会把上一轮点亮的节点清掉重新跑。不清的话第二轮开始时
      // 全部节点已经是「已完成」，看起来像是重试根本没有发生。
      const isNewAttempt = frame.attempt > attemptRef.current;
      if (isNewAttempt) {
        attemptRef.current = frame.attempt;
        setAttempt(frame.attempt);
        setMetrics({ question: { metric: depthLabel } });
        setStageData({ recall: {} });
      }
      setStageData((current) =>
        mergeStageData(isNewAttempt ? { recall: {} } : current, frame),
      );
      if (!key) return;
      setDoneKeys((current) => {
        const base: NodeKey[] = isNewAttempt ? ["question"] : current;
        return base.includes(key) ? base : [...base, key];
      });
      setMetrics((current) => ({
        ...current,
        [key]: { metric: metricOf(frame), elapsedMs: frame.elapsed_ms },
      }));
      return;
    }
    if (frame.type === "answer-delta") {
      setAnswerText((current) => current + frame.text);
      return;
    }
    if (frame.type === "answer") {
      setAnswer(frame);
      setDoneKeys((current) =>
        current.includes("generation") ? current : [...current, "generation"],
      );
      setMetrics((current) => ({
        ...current,
        generation: {
          metric: frame.is_refused ? "拒答" : `${frame.text.length} 字`,
        },
      }));
      return;
    }
    if (frame.type === "done") {
      setSummary((current) => ({
        elapsedMs: frame.elapsed_ms,
        contextCount: frame.context_count,
        fingerprint: current?.fingerprint ?? "",
        attempts: frame.attempts,
        qualityScore: frame.quality_score,
      }));
      return;
    }
    setFailed(true);
    setError(frame.message);
  };

  const run = async () => {
    if (!query.trim() || running) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setError("");
    setFailed(false);
    // 问题在点击那一刻就已确定，直接标记完成，让路线从第一个节点就点亮。
    setDoneKeys(["question"]);
    attemptRef.current = 1;
    setAttempt(1);
    setStageData({ recall: {} });
    setAnswerText("");
    setAnswer(null);
    const request: TraceRequest = {
      query: query.trim(),
      topK,
      budgetMode: useEvaluationBudget ? "evaluation" : "uniform",
      ablation: switches,
      agentic,
      generate,
    };
    setSubmitted(request);
    setBudget(undefined);
    setSummary(null);
    setMetrics({ question: { metric: depthLabel } });
    setRunning(true);
    try {
      await streamRetrieveTrace(request, handleFrame, controller.signal);
    } catch (cause) {
      // 主动中断不是失败：保留已经点亮的节点，让使用者看清走到哪一步。
      if ((cause as Error).name !== "AbortError") {
        setFailed(true);
        setError(describeError(cause));
      }
    } finally {
      setRunning(false);
      abortRef.current = null;
    }
  };

  const stop = () => abortRef.current?.abort();

  const activeSwitches = submitted?.ablation ?? switches;
  const activeGeneration = submitted?.generate ?? generate;
  const activeQuestion = submitted?.query ?? query;
  const graph = useMemo(
    () =>
      buildFlowGraph({
        switches: activeSwitches,
        generate: activeGeneration,
        question: activeQuestion,
        running,
        failed,
        doneKeys,
        metrics,
        activeKey,
        attempt,
      }),
    [
      activeSwitches, activeGeneration, activeQuestion, running, failed,
      doneKeys, metrics, activeKey, attempt,
    ],
  );

  // 顶部一句话说明「现在走到哪一步」，配合画布上点亮的路线快速定位进度。
  // 问题节点在点击时就已完成，不算作「链路跑过」的证据。
  const stageDone = doneKeys.some((key) => key !== "question");
  const nextGroup = visibleGroups(activeSwitches, activeGeneration).find((group) =>
    group.some((key) => !doneKeys.includes(key)),
  );
  const progressLabel = failed
    ? "执行失败"
    : running
      ? `正在执行：${
          (nextGroup ?? []).map((key) => NODE_META[key].title).join(" / ") ||
          "收尾"
        }`
      : stageDone
        ? "已完成"
        : "尚未执行";
  // 自修正开启时把轮次放在顶部：成败往往取决于「第几轮才通过」，
  // 只看最终答案无法判断成本花在哪里。
  const roundLabel =
    activeSwitches.enable_self_correction && stageDone ? `第 ${attempt} 轮` : "";

  return (
    <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
      <aside className="scrollbar-thin w-full shrink-0 overflow-y-auto border-b border-border px-4 py-6 lg:w-[340px] lg:border-r lg:border-b-0">
        <header className="mb-5">
          <h1 className="text-xl font-semibold tracking-tight">检索调试</h1>
          <p className="mt-1.5 text-sm leading-6 text-muted-foreground">
            画布展示最近一次执行的结果。修改参数后重新执行，点击节点查看各阶段的原文与名次。
          </p>
        </header>

        <Card className="mb-4">
          <CardHeader className="p-5">
            <CardTitle className="flex items-center gap-2 text-sm font-medium">
              <Search className="size-4" />
              问题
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
              {useEvaluationBudget ? "稠密召回深度" : "每路召回深度"}
              <Input
                type="number"
                min={1}
                max={100}
                value={topK}
                onChange={(event) => setTopK(Number(event.target.value) || 20)}
                className="w-24"
              />
            </label>
            <div className="flex items-center justify-between gap-3 text-sm">
              <span className="text-muted-foreground">使用检索评测预算</span>
              <Switch
                checked={useEvaluationBudget}
                label="使用检索评测预算"
                onCheckedChange={setUseEvaluationBudget}
              />
            </div>
            {useEvaluationBudget && (
              <p className="text-xs leading-5 text-muted-foreground">
                与评测脚本一致，稀疏和图谱沿用服务配置。执行后点击「问题」查看各路上限。
              </p>
            )}
            <div className="flex items-center justify-between gap-3 text-sm">
              <span className="text-muted-foreground">生成答案（调用 LLM）</span>
              <Switch
                checked={generate}
                label="生成答案"
                onCheckedChange={setGenerate}
              />
            </div>
            {running ? (
              <Button variant="outline" className="w-full" onClick={stop}>
                <Square className="size-3.5 fill-current" />
                中断
              </Button>
            ) : (
              <Button
                className="w-full"
                onClick={() => void run()}
                disabled={!query.trim()}
              >
                <Play className="size-3.5 fill-current" />
                执行检索
              </Button>
            )}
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
              {(Object.keys(ABLATION_LABELS) as Array<keyof AblationSwitches>).map((key) => (
                <div
                  key={key}
                  className="flex items-center justify-between gap-3 py-2.5 text-sm"
                >
                  <span>{ABLATION_LABELS[key]}</span>
                  <Switch
                    checked={switches[key]}
                    label={ABLATION_LABELS[key]}
                    onCheckedChange={() => toggle(key)}
                  />
                </div>
              ))}
            </div>
            <p className="pt-3 text-xs leading-5 text-muted-foreground">
              开启「限定适用手册」后，命中型号时仅检索对应手册。点击图谱召回或精排节点可追踪各段名次。
              开启「查询改写」「HyDE」或「自修正」可能产生 LLM 调用费用。
            </p>
          </CardContent>
        </Card>

        <Card className="mt-4">
          <CardHeader className="p-5">
            <CardTitle className="flex items-center gap-2 text-sm font-medium">
              <SlidersHorizontal className="size-4" />
              自修正参数
            </CardTitle>
          </CardHeader>
          <CardContent className="p-5 pt-0">
            <div className="space-y-3">
              {AGENTIC_FIELDS.map((field) => (
                <label
                  key={field.key}
                  className="flex items-center justify-between gap-3 text-sm"
                  title={field.hint}
                >
                  <span
                    className={cn(
                      "text-muted-foreground",
                      !switches.enable_self_correction && "opacity-45",
                    )}
                  >
                    {field.label}
                  </span>
                  <Input
                    type="number"
                    min={field.min}
                    max={field.max}
                    step={field.step}
                    value={agentic[field.key]}
                    disabled={!switches.enable_self_correction}
                    onChange={(event) =>
                      updateAgentic(field.key, Number(event.target.value))
                    }
                    className="w-24"
                  />
                </label>
              ))}
            </div>
            <p className="pt-3 text-xs leading-5 text-muted-foreground">
              只有开启「自修正」时生效。参数会随请求下发并计入配置指纹，
              两次实验只要参数不同，报告指纹就不同。
            </p>
          </CardContent>
        </Card>
      </aside>

      <div className="relative flex min-h-0 min-w-0 flex-1 flex-col">
        <div className="flex shrink-0 flex-wrap items-center gap-2 border-b border-border px-4 py-2 text-xs text-muted-foreground">
          <span>画布 · 点击节点查看明细</span>
          <span className="flex items-center gap-1.5">
            <span
              className={cn(
                "size-1.5 rounded-full",
                failed
                  ? "bg-rose-500"
                  : running
                    ? "animate-pulse bg-foreground"
                    : stageDone
                    ? "bg-emerald-500"
                    : "bg-muted-foreground/40",
              )}
            />
            {progressLabel}
          </span>
          {roundLabel && <Badge variant="secondary">{roundLabel}</Badge>}
          {summary && (
            <span className="ml-auto flex flex-wrap items-center gap-2">
              {summary.elapsedMs > 0 && (
                <Badge variant="outline">
                  检索耗时 {formatDuration(summary.elapsedMs)}
                </Badge>
              )}
              {summary.contextCount > 0 && (
                <Badge variant="outline">{summary.contextCount} 条上下文</Badge>
              )}
              {activeSwitches.enable_self_correction && summary.attempts !== undefined && (
                <Badge variant="outline">共 {summary.attempts} 轮</Badge>
              )}
              {activeSwitches.enable_self_correction &&
                summary.qualityScore !== undefined && (
                  <Badge variant="outline">
                    质量分 {summary.qualityScore.toFixed(2)}
                  </Badge>
                )}
              {budget && (
                <span title="三路召回上限，实际命中可能更少">
                  稠密 {budget.dense_top_k} · 稀疏 {budget.sparse_top_k} · 图谱 {budget.graph_top_k}
                </span>
              )}
              {summary.fingerprint && <span>指纹 {summary.fingerprint}</span>}
            </span>
          )}
        </div>

        {error && (
          <div className="flex shrink-0 items-start gap-2 border-b border-rose-200 bg-rose-50 px-4 py-2 text-sm text-rose-700">
            <AlertCircle className="mt-0.5 size-4 shrink-0" />
            <span className="whitespace-pre-wrap">{error}</span>
          </div>
        )}

        <div className="relative min-h-[420px] flex-1">
          <FlowCanvas
            nodes={graph.nodes}
            edges={graph.edges}
            onSelect={(key) => setActiveKey(key)}
          />
          {activeKey && (
            <StagePanel
              nodeKey={activeKey}
              question={activeQuestion}
              budget={budget}
              switches={activeSwitches}
              agentic={submitted?.agentic ?? agentic}
              stageData={stageData}
              answerText={answerText}
              answer={answer}
              onClose={() => setActiveKey(null)}
            />
          )}
        </div>
      </div>
    </div>
  );
}

/** 阶段帧对应的画布节点。召回帧按来源映射，其它阶段与节点同名。 */
function stageKeyOf(frame: StageFrame): NodeKey | null {
  if (frame.stage !== "recall") return frame.stage;
  if (frame.payload.source === "dense") return "dense";
  if (frame.payload.source === "sparse") return "sparse";
  // 图谱召回与精排后的图谱增强共用 graph 这个来源名/阶段名，节点必须区分开，
  // 否则召回帧会把「图谱增强」节点提前点亮，画布上并行被显示成串行。
  if (frame.payload.source === "graph") return "graphRecall";
  return null;
}

/** 节点上显示的一行指标：条数 + 是否走了降级路径。 */
function metricOf(frame: StageFrame): string {
  switch (frame.stage) {
    case "query":
      return frame.payload.applied_rewrite || frame.payload.applied_hyde
        ? "已改写"
        : "原样检索";
    case "recall":
      return `${frame.payload.chunks.length} 条`;
    case "fusion": {
      const label =
        frame.payload.method === "rrf"
          ? "RRF"
          : frame.payload.method === "interleave"
            ? "交错"
            : "直出";
      return `${frame.payload.chunks.length} 条 · ${label}`;
    }
    case "rerank":
      return `${frame.payload.chunks.length} 条${
        frame.payload.applied ? "" : " · 降级"
      }`;
    case "context":
      return `${frame.payload.chunks.length} 条上下文`;
    case "graph":
      return `${frame.payload.paths.length} 条关系链`;
    case "evaluate":
      return `${frame.payload.score.toFixed(2)} · ${
        frame.payload.passed ? "通过" : "未通过"
      }`;
  }
}

function mergeStageData(current: StageData, frame: StageFrame): StageData {
  switch (frame.stage) {
    case "query":
      return { ...current, query: frame.payload };
    case "recall":
      return {
        ...current,
        recall: { ...current.recall, [frame.payload.source]: frame.payload },
      };
    case "fusion":
      return { ...current, fusion: frame.payload };
    case "rerank":
      return { ...current, rerank: frame.payload };
    case "context":
      return { ...current, context: frame.payload };
    case "graph":
      return { ...current, graph: frame.payload };
    case "evaluate":
      return { ...current, evaluate: frame.payload };
  }
}
