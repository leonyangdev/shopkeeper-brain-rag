"use client";

import { AlertCircle, Play, Square } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { DebugSettings } from "@/components/debug/debug-settings";
import { FlowCanvas } from "@/components/debug/flow-canvas";
import {
  NODE_META,
  buildFlowGraph,
  type NodeKey,
  type NodeMetric,
} from "@/components/debug/flow-graph";
import { QuestionPicker } from "@/components/debug/question-picker";
import {
  StagePanel,
  type StageData,
} from "@/components/debug/stage-panel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { describeError, getHealth } from "@/lib/api";
import { streamRetrieveTrace, type TraceRequest } from "@/lib/trace-stream";
import {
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
  // 下一次实验的参数可以预先编辑。画布和快照始终对应真正送出的请求，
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

  // 题面变化时清空旧轨迹，否则切到另一题后仍能点开上一题的候选和答案。
  // 仅修改实验参数则保留上次结果，方便对照节点明细后再决定是否重新执行。
  const resetTrace = () => {
    setError("");
    setFailed(false);
    attemptRef.current = 1;
    setAttempt(1);
    setStageData({ recall: {} });
    setAnswerText("");
    setAnswer(null);
    setBudget(undefined);
    setSummary(null);
  };

  const changeQuestion = (text: string) => {
    if (text === query || running) return;
    setQuery(text);
    setActiveKey(null);
    if (submitted) {
      resetTrace();
      setSubmitted(null);
      setMetrics({});
      setDoneKeys([]);
    }
  };

  const run = async () => {
    if (!query.trim() || running) return;
    const controller = new AbortController();
    abortRef.current = controller;
    resetTrace();
    // 问题在点击那一刻就已确定，直接标记完成，让路线从第一个节点就点亮。
    setDoneKeys(["question"]);
    const request: TraceRequest = {
      query: query.trim(),
      topK,
      budgetMode: useEvaluationBudget ? "evaluation" : "uniform",
      ablation: switches,
      agentic,
      generate,
    };
    setSubmitted(request);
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
  const progressLabel = failed
    ? "执行失败"
    : running
      ? `正在执行：${
          (graph.nextGroup ?? []).map((key) => NODE_META[key].title).join(" / ") ||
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
    <div className="scrollbar-thin flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto">
      <section className="shrink-0 border-b px-4 py-4 sm:px-6">
        <header className="mb-3 flex items-center justify-between gap-3">
          <h1 className="text-xl font-semibold tracking-tight">检索调试</h1>
          <DebugSettings
            switches={switches}
            agentic={agentic}
            onToggle={toggle}
            onChange={updateAgentic}
          />
        </header>
        <div className="rounded-2xl border bg-card p-3 shadow-xs">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <label htmlFor="debug-question" className="text-sm font-medium">问题</label>
            <QuestionPicker value={query} disabled={running} onSelect={changeQuestion} />
          </div>
          <Textarea
            id="debug-question"
            value={query}
            onChange={(event) => changeQuestion(event.target.value)}
            readOnly={running}
            rows={2}
            className="mt-2 max-h-36 min-h-14 field-sizing-content rounded-lg border-0 bg-muted/50 text-[15px] leading-6"
            placeholder="输入要调试的问题，或从题库选择"
          />
          <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3 text-sm text-muted-foreground">
            <label className="flex items-center gap-2">
              {useEvaluationBudget ? "稠密召回深度" : "每路召回深度"}
              <Input
                type="number"
                min={1}
                max={100}
                value={topK}
                onChange={(event) => setTopK(Number(event.target.value) || 20)}
                className="h-8 w-[4.5rem] rounded-lg text-foreground"
              />
            </label>
            <div className="flex items-center gap-2">
              <Switch
                checked={useEvaluationBudget}
                label="使用检索评测预算"
                onCheckedChange={setUseEvaluationBudget}
              />
              使用检索评测预算
            </div>
            <div className="flex items-center gap-2">
              <Switch checked={generate} label="生成答案" onCheckedChange={setGenerate} />
              生成答案（LLM）
            </div>
            {running ? (
              <Button variant="outline" className="ml-auto" onClick={stop}>
                <Square className="size-3.5 fill-current" />
                中断
              </Button>
            ) : (
              <Button className="ml-auto" onClick={() => void run()} disabled={!query.trim()}>
                <Play className="size-3.5 fill-current" />
                执行检索
              </Button>
            )}
          </div>
          {useEvaluationBudget && (
            <p className="mt-2 text-xs leading-5 text-muted-foreground">
              与评测脚本一致，稀疏和图谱沿用服务配置。执行后点击「问题」查看各路上限。
            </p>
          )}
        </div>
      </section>

      <div className="relative flex min-h-[410px] min-w-0 flex-1 flex-col">
        {/* 为完成时的耗时徽标预留高度，避免最后一帧挤压画布并重置用户的缩放。 */}
        <div className="scrollbar-thin flex h-11 shrink-0 items-center gap-3 overflow-x-auto border-b border-border px-4 text-xs whitespace-nowrap text-muted-foreground sm:px-6">
          <span className="font-medium text-foreground">检索流程</span>
          <span className="flex items-center gap-1.5" role="status">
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
          {!summary && <span className="ml-auto">拖动画布平移 · 点击节点查看明细</span>}
          {summary && (
            <span className="ml-auto flex items-center gap-2">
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

        <div className="relative min-h-[360px] flex-1">
          <FlowCanvas graph={graph} onSelect={setActiveKey} />
          {activeKey && graph.nodes.some((node) => node.id === activeKey) && (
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
