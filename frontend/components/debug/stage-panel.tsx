"use client";

import { X } from "lucide-react";

import { NODE_META, type NodeKey } from "@/components/debug/flow-canvas";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type {
  AblationSwitches,
  AgenticParams,
  AnswerPayload,
  ContextStagePayload,
  EvaluateStagePayload,
  FusionStagePayload,
  GraphStagePayload,
  QueryStagePayload,
  RecallStagePayload,
  RerankStagePayload,
  RetrievalBudget,
  RetrievedChunk,
} from "@/lib/types";
import { ABLATION_LABELS, AGENTIC_FIELDS } from "@/lib/types";

/** 各阶段收到的数据。字段缺失表示该阶段还没跑完或被关闭。 */
export interface StageData {
  query?: QueryStagePayload;
  recall: Record<string, RecallStagePayload>;
  fusion?: FusionStagePayload;
  rerank?: RerankStagePayload;
  context?: ContextStagePayload;
  graph?: GraphStagePayload;
  evaluate?: EvaluateStagePayload;
}

const FUSION_METHOD_LABEL: Record<FusionStagePayload["method"], string> = {
  rrf: "RRF 倒数排名融合",
  interleave: "按名次交错拼接（融合关闭时的降级路径）",
  single: "单路直出（只有一路召回）",
};

/**
 * 召回节点 → 召回帧里的来源名。
 *
 * 只有图谱这一路两边不同名：节点叫 `graphRecall`（与精排后的图谱增强
 * `graph` 区分），后端帧里的来源仍是 `graph`。其余节点名与来源名一致。
 */
const RECALL_SOURCE_OF_NODE: Record<"dense" | "sparse" | "graphRecall", string> = {
  dense: "dense",
  sparse: "sparse",
  graphRecall: "graph",
};

/**
 * 节点详情面板。
 *
 * 画布只回答「走到哪一步」，真正要排查的 chunk 明细放在这里：面板常驻会
 * 把画布挤成一条窄缝，改为点击节点后从右侧滑出。
 */
export function StagePanel({
  nodeKey,
  question,
  budget,
  switches,
  agentic,
  stageData,
  answerText,
  answer,
  onClose,
}: {
  nodeKey: NodeKey;
  question: string;
  budget?: RetrievalBudget;
  switches: AblationSwitches;
  agentic: AgenticParams;
  stageData: StageData;
  answerText: string;
  answer: AnswerPayload | null;
  onClose: () => void;
}) {
  const meta = NODE_META[nodeKey];

  return (
    <aside className="absolute inset-y-0 right-0 z-20 flex w-full max-w-[440px] flex-col border-l border-border bg-card shadow-xl">
      <header className="flex shrink-0 items-center justify-between gap-2 border-b border-border px-4 py-3">
        <div className="min-w-0">
          <h2 className="truncate text-sm font-medium">{meta.title}</h2>
          <p className="truncate text-xs text-muted-foreground">{meta.subtitle}</p>
        </div>
        <Button variant="ghost" size="icon" aria-label="关闭面板" onClick={onClose}>
          <X className="size-4" />
        </Button>
      </header>

      <div className="scrollbar-thin min-h-0 flex-1 space-y-3 overflow-y-auto px-4 py-4">
        {nodeKey === "question" && (
          <QuestionDetail
            question={question}
            budget={budget}
            switches={switches}
            agentic={agentic}
          />
        )}
        {nodeKey === "query" && <QueryDetail payload={stageData.query} />}
        {(nodeKey === "dense" ||
          nodeKey === "sparse" ||
          nodeKey === "graphRecall") && (
          <ChunkList
            chunks={stageData.recall[RECALL_SOURCE_OF_NODE[nodeKey]]?.chunks ?? []}
            emptyText="该路召回还没有产出数据。"
            trace={nodeKey === "graphRecall" ? stageData : undefined}
          />
        )}
        {nodeKey === "fusion" && (
          <FusionDetail payload={stageData.fusion} />
        )}
        {nodeKey === "rerank" && <RerankDetail trace={stageData} />}
        {nodeKey === "context" && (
          <>
            <ChunkList
              chunks={stageData.context?.chunks ?? []}
              emptyText="上下文还没有产出数据。"
            />
            {stageData.graph && stageData.graph.paths.length > 0 && (
              <PathList paths={stageData.graph.paths} />
            )}
          </>
        )}
        {nodeKey === "graph" && (
          <PathList paths={stageData.graph?.paths ?? []} />
        )}
        {nodeKey === "evaluate" && <EvaluateDetail payload={stageData.evaluate} />}
        {nodeKey === "generation" && (
          <GenerationDetail answerText={answerText} answer={answer} />
        )}
      </div>
    </aside>
  );
}

function QuestionDetail({
  question,
  budget,
  switches,
  agentic,
}: {
  question: string;
  budget?: RetrievalBudget;
  switches: AblationSwitches;
  agentic: AgenticParams;
}) {
  return (
    <>
      <Section title="问题原文">
        <p className="whitespace-pre-wrap text-sm leading-6">{question}</p>
      </Section>
      <Section title="各阶段候选上限">
        {budget ? (
          <div className="space-y-1 text-sm tabular-nums text-muted-foreground">
            <p>稠密 {budget.dense_top_k} · 稀疏 {budget.sparse_top_k} · 图谱 {budget.graph_top_k}</p>
            <p>融合 {budget.fusion_top_k} · 精排输入 {budget.rerank_candidate_top_k}</p>
            <p>精排输出 {budget.rerank_output_top_k} · 上下文 {budget.context_top_k}</p>
            <p className="text-xs">这是基础预算。实际入选数量与动态扩展请查看对应节点。</p>
          </div>
        ) : (
          <p className="text-sm text-muted-foreground">尚未收到本次请求的预算。</p>
        )}
      </Section>
      <Section title="开关快照">
        <ul className="space-y-1">
          {(Object.keys(ABLATION_LABELS) as Array<keyof AblationSwitches>).map(
            (key) => (
              <li
                key={key}
                className="flex items-center justify-between text-sm"
              >
                <span className="text-muted-foreground">
                  {ABLATION_LABELS[key]}
                </span>
                <Badge variant={switches[key] ? "success" : "secondary"}>
                  {switches[key] ? "开" : "关"}
                </Badge>
              </li>
            ),
          )}
        </ul>
      </Section>
      {switches.enable_self_correction && (
        <Section title="自修正参数">
          <ul className="space-y-1">
            {AGENTIC_FIELDS.map((field) => (
              <li
                key={field.key}
                className="flex items-center justify-between text-sm"
              >
                <span className="text-muted-foreground">{field.label}</span>
                <span className="tabular-nums">{agentic[field.key]}</span>
              </li>
            ))}
          </ul>
        </Section>
      )}
    </>
  );
}

function QueryDetail({ payload }: { payload?: QueryStagePayload }) {
  if (!payload) {
    return <Empty text="查询理解还没有产出数据。" />;
  }
  return (
    <>
      <Section title="实际用于召回的检索式">
        <p className="whitespace-pre-wrap text-sm leading-6">
          {payload.retrieval_query}
        </p>
      </Section>
      <Section title="生效的技术">
        <ul className="space-y-1 text-sm text-muted-foreground">
          <li>查询改写：{payload.applied_rewrite ? "已执行" : "未启用"}</li>
          <li>HyDE 假设文档：{payload.applied_hyde ? "已执行" : "未启用"}</li>
        </ul>
      </Section>
    </>
  );
}

function FusionDetail({ payload }: { payload?: FusionStagePayload }) {
  if (!payload) return <Empty text="融合阶段还没有产出数据。" />;
  return (
    <>
      <Section title="融合方式">
        <p className="text-sm text-muted-foreground">
          {FUSION_METHOD_LABEL[payload.method]}
        </p>
      </Section>
      <ChunkList chunks={payload.chunks} emptyText="融合没有候选。" showSource />
    </>
  );
}

function RerankDetail({ trace }: { trace: StageData }) {
  const payload = trace.rerank;
  if (!payload) return <Empty text="精排阶段还没有产出数据。" />;
  return (
    <>
      <Section title="精排状态">
        <p className="text-sm text-muted-foreground">
          {payload.applied
            ? `已对 ${payload.candidates} 条候选重排`
            : "本轮没有可用的整题精排分数"}
        </p>
        <p className="mt-1 text-xs leading-5 text-muted-foreground">
          按跳精排和图谱证据覆盖会改变最终顺序。在图谱召回节点还可查看落榜的段落。
        </p>
      </Section>
      <ChunkList chunks={payload.chunks} emptyText="精排没有候选。" showSource trace={trace} />
    </>
  );
}

function EvaluateDetail({ payload }: { payload?: EvaluateStagePayload }) {
  if (!payload) return <Empty text="质量闸门还没有产出数据。" />;
  return (
    <>
      <Section title="判定">
        <p className="text-sm text-muted-foreground">
          综合分 {payload.score.toFixed(2)} ·{" "}
          {payload.passed ? "通过，继续生成" : "未通过，回到查询理解重试"}
        </p>
      </Section>
      {payload.reasons.length > 0 && (
        <Section title="不达标原因">
          <ul className="space-y-1">
            {payload.reasons.map((reason) => (
              <li
                key={reason}
                className="rounded-lg bg-muted/50 px-2.5 py-1.5 text-xs leading-6"
              >
                {reason}
              </li>
            ))}
          </ul>
        </Section>
      )}
    </>
  );
}

function GenerationDetail({
  answerText,
  answer,
}: {
  answerText: string;
  answer: AnswerPayload | null;
}) {
  const text = answer?.text || answerText;
  if (!text && !answer) {
    return <Empty text="等待生成…" />;
  }
  return (
    <>
      {answer?.is_refused && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
          已拒答：{answer.refused_reason || "现有资料不足以回答"}
        </div>
      )}
      <Section title="答案">
        <p className="whitespace-pre-wrap text-sm leading-7">{text}</p>
      </Section>
      {answer && answer.citations.length > 0 && (
        <Section title={`引用 · ${answer.citations.length} 条`}>
          <ul className="space-y-2">
            {answer.citations.map((citation) => (
              <li
                key={`${citation.chunk_id}-${citation.index}`}
                className="rounded-xl border border-border bg-background px-3 py-2"
              >
                <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                  <span className="inline-flex size-5 items-center justify-center rounded-full bg-muted font-semibold text-foreground">
                    {citation.index}
                  </span>
                  <span className="truncate">{citation.file_name}</span>
                  <span>第 {citation.page_no} 页</span>
                </div>
                {citation.snippet && (
                  <p className="mt-1 text-xs leading-6 text-muted-foreground">
                    {citation.snippet}
                  </p>
                )}
              </li>
            ))}
          </ul>
        </Section>
      )}
    </>
  );
}

/** 同一个切片可被多路同时召回，必须跨阶段按 ID 找名次，不能依赖首个来源标签。 */
function RankTrail({ id, trace }: { id: string; trace: StageData }) {
  const rank = (ids?: string[] | null) => {
    if (ids == null) return "未记录";
    const index = ids.indexOf(id);
    return index < 0 ? "—" : index + 1;
  };
  const chunksRank = (chunks?: RetrievedChunk[]) =>
    rank(chunks?.map((chunk) => chunk.chunk_id));
  const positions = [
    ["图路", chunksRank(trace.recall.graph?.chunks)],
    ["融合", chunksRank(trace.fusion?.chunks)],
    ["送评", rank(trace.rerank?.input_chunk_ids)],
    ["整题", rank(trace.rerank?.semantic_chunk_ids)],
    ["最终", chunksRank(trace.rerank?.chunks)],
    ["上下文", chunksRank(trace.context?.chunks)],
  ] as const;

  return (
    <dl className="mt-2 grid grid-cols-3 gap-y-1 rounded-lg bg-muted/50 py-1.5 text-center text-[11px] sm:grid-cols-6">
      {positions.map(([stage, position]) => (
        <div key={stage}>
          <dt className="text-muted-foreground">{stage}</dt>
          <dd className="font-medium tabular-nums">{position}</dd>
        </div>
      ))}
    </dl>
  );
}

function ChunkList({
  chunks,
  emptyText,
  showSource = false,
  trace,
}: {
  chunks: RetrievedChunk[];
  emptyText: string;
  showSource?: boolean;
  trace?: StageData;
}) {
  if (chunks.length === 0) return <Empty text={emptyText} />;
  return (
    <Section title={`${chunks.length} 条 chunk`}>
      {trace?.rerank && (
        <p className="text-xs leading-5 text-muted-foreground">
          数字表示阶段内的位置。「送评」是补全后的输入顺序，「整题」是模型原始名次，横线表示该阶段未入选。
        </p>
      )}
      <ul className="space-y-2">
        {chunks.map((chunk) => (
          <li
            key={`${chunk.source}-${chunk.chunk_id}`}
            className="rounded-xl border border-border bg-background px-3 py-2.5"
          >
            <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
              <span className="inline-flex size-5 items-center justify-center rounded-full bg-muted font-semibold text-foreground">
                {chunk.rank}
              </span>
              {showSource && <Badge variant="outline">{chunk.source}</Badge>}
              <span className="min-w-0 truncate">{chunk.file_name}</span>
              <span>第 {chunk.page_no} 页</span>
              <span className="ml-auto">score {chunk.score.toFixed(4)}</span>
            </div>
            {chunk.heading_path && (
              <p className="mt-1 text-xs text-muted-foreground">
                {chunk.heading_path}
              </p>
            )}
            {trace?.rerank && <RankTrail id={chunk.chunk_id} trace={trace} />}
            <p className="mt-1.5 whitespace-pre-wrap text-xs leading-6">
              {chunk.text}
            </p>
          </li>
        ))}
      </ul>
    </Section>
  );
}

function PathList({ paths }: { paths: string[] }) {
  if (paths.length === 0) {
    return <Empty text="暂无关系链：问题未链接到图谱实体，或增强器为空实现。" />;
  }
  return (
    <Section title={`关系链 · ${paths.length} 条`}>
      <ul className="space-y-1">
        {paths.map((path) => (
          <li
            key={path}
            className="rounded-lg bg-muted/50 px-2.5 py-1.5 text-xs leading-6"
          >
            {path}
          </li>
        ))}
      </ul>
    </Section>
  );
}

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="space-y-1.5">
      <h3 className="text-xs font-medium text-muted-foreground">{title}</h3>
      {children}
    </section>
  );
}

function Empty({ text }: { text: string }) {
  return <p className="text-sm text-muted-foreground">{text}</p>;
}
