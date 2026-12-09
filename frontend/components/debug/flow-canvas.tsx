"use client";

import "@xyflow/react/dist/style.css";

import {
  Background,
  Controls,
  Handle,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import { AlertCircle, CheckCircle2, Circle, Loader2 } from "lucide-react";

import type { AblationSwitches } from "@/lib/types";
import { cn, formatDuration } from "@/lib/utils";

export type NodeKey =
  | "question"
  | "query"
  | "dense"
  | "sparse"
  // 图谱召回与稠密、稀疏同属并行召回，节点名不能叫 graph —— 那个名字属于
  // 精排之后的图谱增强，两者共用一个开关但处在链路的不同位置。
  | "graphRecall"
  | "fusion"
  | "rerank"
  | "context"
  | "graph"
  // 自修正开启时才出现：判定本轮上下文是否达标，决定继续生成还是回到查询理解。
  | "evaluate"
  | "generation";

export type NodeStatus = "idle" | "running" | "done" | "error";

export interface NodeMetric {
  metric: string;
  elapsedMs?: number;
}

export interface StageNodeData extends Record<string, unknown> {
  title: string;
  subtitle: string;
  status: NodeStatus;
  metric: string;
  elapsedMs?: number;
  active: boolean;
}

export type StageNode = Node<StageNodeData, "stage">;

const NODE_WIDTH = 176;
// 节点卡片的实际高度（标题 + 副标题 + 指标行 + 内边距）。只用于给纵向堆叠
// 的并行组留间距，不需要像素级精确 —— 估小了会让第二行贴住召回组。
const NODE_HEIGHT = 96;
const COLUMN_PITCH = 236;
const MAIN_Y = 90;
const RECALL_TOP = 10;
const RECALL_PITCH = 160;
const SECOND_ROW_Y = 400;
const ROW_GAP = 44;

/**
 * 节点所在行。
 *
 * 链路拉成一条直线会横向撑到 1800px 以上，画布为了「全部可见」只能缩到
 * 0.4 倍以下，节点文字就糊了。折成两行：宽度减半、间距反而更松，同时
 * 保持从左到右的阅读顺序，换行的那条连线由点亮状态提示方向。
 */
const ROW_OF: Record<NodeKey, 0 | 1> = {
  question: 0,
  query: 0,
  dense: 0,
  sparse: 0,
  graphRecall: 0,
  fusion: 0,
  rerank: 1,
  context: 1,
  graph: 1,
  evaluate: 1,
  generation: 1,
};

export const NODE_META: Record<NodeKey, { title: string; subtitle: string }> = {
  question: { title: "问题", subtitle: "用户输入" },
  query: { title: "查询理解", subtitle: "改写 · HyDE" },
  dense: { title: "稠密召回", subtitle: "BGE-M3 向量" },
  sparse: { title: "稀疏召回", subtitle: "词权重向量" },
  graphRecall: { title: "图谱召回", subtitle: "实体链接 · 多跳路径" },
  fusion: { title: "RRF 融合", subtitle: "倒数排名融合" },
  rerank: { title: "BGE 精排", subtitle: "cross-encoder" },
  context: { title: "上下文", subtitle: "截断送入 Prompt" },
  graph: { title: "图谱增强", subtitle: "为上下文附加关系链" },
  evaluate: { title: "质量闸门", subtitle: "达标才生成" },
  generation: { title: "LLM 生成", subtitle: "DeepSeek" },
};

/**
 * 画布上会出现的节点分组。
 *
 * 分组而不是平铺列表：稠密、稀疏与图谱召回是并行的，必须同时处于「运行中」，
 * 按顺序点亮会把并行伪装成串行。
 * 关闭的模块直接不出现在分组里 —— 画布只反映真实执行的链路。
 *
 * 图谱在链路里出现两次，位置与职责都不同，不能合并成一个节点：
 * - `graphRecall` 与稠密/稀疏并列，是第三路召回，参与 RRF 融合；
 * - `graph` 在上下文之后，只给已选中的切片附加关系链，不引入新候选。
 * 两者共用 `enable_graph_recall` 开关，因为后端装配时图谱增强同样由它决定。
 */
export function visibleGroups(
  switches: AblationSwitches,
  generate: boolean,
): NodeKey[][] {
  const groups: NodeKey[][] = [["question"], ["query"]];
  const recall: NodeKey[] = [];
  if (switches.enable_dense_recall) recall.push("dense");
  if (switches.enable_sparse_recall) recall.push("sparse");
  if (switches.enable_graph_recall) recall.push("graphRecall");
  if (recall.length > 0) groups.push(recall);
  // RRF 只有在两路以上召回时才有意义；单路时融合阶段只是直出，不画节点。
  if (switches.enable_fusion && recall.length > 1) groups.push(["fusion"]);
  if (switches.enable_rerank) groups.push(["rerank"]);
  groups.push(["context"]);
  if (switches.enable_graph_recall) groups.push(["graph"]);
  // 质量闸门只在自修正开启时存在：直线路径不评估上下文，直接生成或拒答。
  if (switches.enable_self_correction) groups.push(["evaluate"]);
  if (generate) groups.push(["generation"]);
  return groups;
}

export interface FlowGraphInput {
  switches: AblationSwitches;
  generate: boolean;
  question: string;
  running: boolean;
  failed: boolean;
  doneKeys: NodeKey[];
  metrics: Partial<Record<NodeKey, NodeMetric>>;
  activeKey: NodeKey | null;
  /** 当前第几轮检索。大于 1 时把「质量闸门 → 查询理解」的回边点亮。 */
  attempt?: number;
}

/** 由开关、进度与指标算出画布的节点与连线。纯函数，便于推理与复用。 */
export function buildFlowGraph(input: FlowGraphInput): {
  nodes: StageNode[];
  edges: Edge[];
} {
  const groups = visibleGroups(input.switches, input.generate);
  const nextGroup = groups.find((group) =>
    group.some((key) => !input.doneKeys.includes(key)),
  );

  const columns = new Map<NodeKey, number>();
  let columnOfRow: [number, number] = [0, 0];
  for (const group of groups) {
    const row = ROW_OF[group[0]];
    for (const key of group) columns.set(key, columnOfRow[row]);
    columnOfRow[row] += 1;
  }

  // 并行召回组会纵向堆叠，三路全开时最下面一路会压到第二行上。
  // 第二行按实际路数下移，保证节点之间始终留出间距。
  const recallSize = groups.reduce((max, group) => Math.max(max, group.length), 1);
  const secondRowY = Math.max(
    SECOND_ROW_Y,
    RECALL_TOP + (recallSize - 1) * RECALL_PITCH + NODE_HEIGHT + ROW_GAP,
  );

  const nodes: StageNode[] = [];
  for (const group of groups) {
    for (const key of group) {
      const done = input.doneKeys.includes(key);
      const status: NodeStatus = done
        ? "done"
        : input.failed
          ? "error"
          : input.running && nextGroup?.includes(key)
            ? "running"
            : "idle";
      const x = (columns.get(key) ?? 0) * COLUMN_PITCH;
      const rowY = ROW_OF[key] === 0 ? MAIN_Y : secondRowY;
      // 组内按注册顺序自上而下堆叠，而不是写死「dense 在上、其余在下」：
      // 关掉稠密只留稀疏与图谱时，写死的判断会让两路重叠在同一个位置。
      const y =
        group.length > 1
          ? RECALL_TOP + group.indexOf(key) * RECALL_PITCH
          : rowY;
      const meta = NODE_META[key];
      nodes.push({
        id: key,
        type: "stage",
        position: { x, y },
        data: {
          title: meta.title,
          subtitle: key === "question" ? input.question : meta.subtitle,
          status,
          metric: input.metrics[key]?.metric ?? "",
          elapsedMs: input.metrics[key]?.elapsedMs,
          active: input.activeKey === key,
        },
      });
    }
  }

  const edges: Edge[] = [];
  for (let index = 0; index < groups.length - 1; index += 1) {
    for (const source of groups[index]) {
      for (const target of groups[index + 1]) {
        const sourceDone = input.doneKeys.includes(source);
        const targetDone = input.doneKeys.includes(target);
        const targetRunning =
          input.running && (nextGroup?.includes(target) ?? false);
        // 「路线点亮」的三种状态：
        // - 未走到：淡灰细线
        // - 正在流入：全亮 + 虚线流动
        // - 已走完：半亮实线，保留整条已完成的路径
        const flowing = sourceDone && targetRunning;
        const traversed = sourceDone && (targetDone || targetRunning);
        edges.push({
          id: `${source}-${target}`,
          source,
          target,
          type: "smoothstep",
          animated: flowing,
          className: flowing
            ? "stroke-foreground! stroke-[2.5]!"
            : traversed
              ? "stroke-foreground/60! stroke-2!"
              : "stroke-foreground/20!",
        });
      }
    }
  }

  // 自修正的回边：质量闸门未通过时回到查询理解。
  // 单独画一条反向边而不是让主链路成环，是为了让「正常前进」与「重试」
  // 在画布上可区分 —— 两者混在同一条线上，使用者分不清现在是在重试
  // 还是链路本来就这么长。
  if (groups.some((group) => group.includes("evaluate"))) {
    const retried = (input.attempt ?? 1) > 1;
    edges.push({
      id: "evaluate-query",
      source: "evaluate",
      target: "query",
      type: "smoothstep",
      animated: retried,
      style: retried ? { strokeDasharray: "5 4" } : undefined,
      className: retried
        ? "stroke-amber-500! stroke-2!"
        : "stroke-foreground/15!",
    });
  }
  return { nodes, edges };
}

function StatusIcon({ status }: { status: NodeStatus }) {
  if (status === "running") {
    return <Loader2 className="size-3.5 shrink-0 animate-spin text-foreground" />;
  }
  if (status === "done") {
    return <CheckCircle2 className="size-3.5 shrink-0 text-emerald-600" />;
  }
  if (status === "error") {
    return <AlertCircle className="size-3.5 shrink-0 text-rose-600" />;
  }
  return <Circle className="size-3.5 shrink-0 text-muted-foreground/50" />;
}

function StageNodeView({ data }: NodeProps<StageNode>) {
  return (
    <div
      style={{ width: NODE_WIDTH }}
      className={cn(
        "rounded-2xl border bg-card px-3 py-2.5 transition-colors",
        // 走到的节点用更强的边框标出，配合点亮后的连线形成一条可见的路线。
        data.status === "running" &&
          "border-foreground ring-4 ring-foreground/10",
        data.status === "done" && "border-foreground/35",
        data.status === "error" && "border-rose-300 ring-4 ring-rose-500/10",
        data.status === "idle" && "border-border/70 opacity-60",
        // 选中态用 outline 而不是 ring：ring 已被运行态占用，两者叠加时
        // 谁生效取决于样式表顺序，outline 是独立属性，不会互相覆盖。
        data.active && "outline-2 outline-offset-2 outline-foreground/25",
      )}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!size-1.5 !border-0 !bg-foreground/30"
      />
      <div className="flex items-center gap-1.5">
        <StatusIcon status={data.status} />
        <span className="truncate text-[13px] font-medium">{data.title}</span>
      </div>
      <p className="mt-1 truncate text-[11px] text-muted-foreground">
        {data.subtitle}
      </p>
      <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
        <span className="truncate">{data.metric}</span>
        {data.elapsedMs !== undefined && (
          <span className="shrink-0">{formatDuration(data.elapsedMs)}</span>
        )}
      </div>
      <Handle
        type="source"
        position={Position.Right}
        className="!size-1.5 !border-0 !bg-foreground/30"
      />
    </div>
  );
}

// nodeTypes 必须是稳定引用：每次渲染新建对象会让 React Flow 重建所有节点。
const nodeTypes = { stage: StageNodeView };

export function FlowCanvas({
  nodes,
  edges,
  onSelect,
}: {
  nodes: StageNode[];
  edges: Edge[];
  onSelect: (key: NodeKey) => void;
}) {
  return (
    <ReactFlow
      nodes={nodes}
      edges={edges}
      nodeTypes={nodeTypes}
      fitView
      fitViewOptions={{ padding: 0.12 }}
      minZoom={0.3}
      maxZoom={1.6}
      nodesDraggable={false}
      nodesConnectable={false}
      onNodeClick={(_, node) => onSelect(node.id as NodeKey)}
      className="h-full w-full"
    >
      <Background gap={22} size={1} className="!bg-background" />
      <Controls showInteractive={false} />
    </ReactFlow>
  );
}