/**
 * 把检索请求的开关和阶段帧映射成流程图。这里只计算节点、连线和可见范围，
 * 不访问 DOM，便于逐一验证不同消融组合，也让 SSE 消息与画布缩放互不干扰。
 */
import type { BuiltInEdge, Node, Viewport } from "@xyflow/react";

import type { AblationSwitches } from "@/lib/types";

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

// 让节点测量、连线和视口共用一套几何尺寸。长题面只在卡片内省略，
// 否则每次换题、收到耗时等数据时都会改变整条链路的位置。
const NODE_WIDTH = 120;
const NODE_HEIGHT = 96;
const COLUMN_PITCH = NODE_WIDTH + 32;
const RECALL_PITCH = NODE_HEIGHT + 24;
const RETRY_GAP = 32;

export const NODE_META: Record<NodeKey, { title: string; subtitle: string }> = {
  question: { title: "问题", subtitle: "用户输入" },
  query: { title: "查询理解", subtitle: "改写 · HyDE" },
  dense: { title: "稠密召回", subtitle: "BGE-M3 向量" },
  sparse: { title: "稀疏召回", subtitle: "词权重向量" },
  graphRecall: { title: "图谱召回", subtitle: "实体多跳路径" },
  fusion: { title: "RRF 融合", subtitle: "倒数排名融合" },
  rerank: { title: "BGE 精排", subtitle: "cross-encoder" },
  context: { title: "上下文", subtitle: "筛选与截断" },
  graph: { title: "图谱增强", subtitle: "附加关系链" },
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
function visibleGroups(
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

export interface FlowBounds {
  width: number;
  height: number;
  // 自修正回边只延伸到下方，居中时需要把整条主轴向上移半个回边高度。
  retryGap: number;
}

export interface FlowGraph {
  nodes: StageNode[];
  edges: BuiltInEdge[];
  nextGroup?: NodeKey[];
  bounds: FlowBounds;
}

/** 从同一份分组推导节点、进度和连线，防止页面提示的执行阶段和画布不一致。 */
export function buildFlowGraph(input: FlowGraphInput): FlowGraph {
  const groups = visibleGroups(input.switches, input.generate);
  const nextGroup = groups.find((group) =>
    group.some((key) => !input.doneKeys.includes(key)),
  );

  const nodes: StageNode[] = [];
  // 一列只表示一个执行阶段。串行节点始终共用 y=0 主轴，只有并行组
  // 在同一列内围绕主轴对称展开。关闭任一路后，其余分支自动重新居中。
  for (const [column, group] of groups.entries()) {
    for (const [index, key] of group.entries()) {
      const done = input.doneKeys.includes(key);
      const status: NodeStatus = done
        ? "done"
        : input.failed
          ? "error"
          : input.running && nextGroup?.includes(key)
            ? "running"
            : "idle";
      const x = column * COLUMN_PITCH;
      const y = (index - (group.length - 1) / 2) * RECALL_PITCH;
      const meta = NODE_META[key];
      nodes.push({
        id: key,
        type: "stage",
        width: NODE_WIDTH,
        height: NODE_HEIGHT,
        position: { x, y },
        ariaLabel: meta.title,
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

  const edges: BuiltInEdge[] = [];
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
          // 两端的连接点各占几像素，转折点需落在两点之间，避免短线反向重叠。
          pathOptions: { offset: (COLUMN_PITCH - NODE_WIDTH) / 4 },
          animated: flowing,
          // React Flow 把 class 放在外层 g，实际画线的 path 从父级读取主题变量。
          className: flowing
            ? "text-foreground [--xy-edge-stroke:currentColor] [--xy-edge-stroke-width:2.5px]"
            : traversed
              ? "text-foreground/60 [--xy-edge-stroke:currentColor] [--xy-edge-stroke-width:2px]"
              : "text-foreground/30 [--xy-edge-stroke:currentColor]",
        });
      }
    }
  }

  // 从两个底部端口绕到最下方的召回分支之外，避免重试线横穿正常路径。
  const lowestBranch = Math.max(...nodes.map((node) => node.position.y));
  const retryGap = input.switches.enable_self_correction ? RETRY_GAP : 0;
  if (retryGap) {
    const retried = (input.attempt ?? 1) > 1;
    edges.push({
      id: "evaluate-query",
      source: "evaluate",
      sourceHandle: "retry",
      target: "query",
      targetHandle: "retry",
      type: "smoothstep",
      pathOptions: { offset: lowestBranch + retryGap },
      animated: retried,
      className: retried
        ? "text-amber-600 [--xy-edge-stroke:currentColor] [--xy-edge-stroke-width:2px]"
        : "text-foreground/30 [--xy-edge-stroke:currentColor] [stroke-dasharray:5_4]",
    });
  }
  return {
    nodes,
    edges,
    nextGroup,
    bounds: {
      width: (groups.length - 1) * COLUMN_PITCH + NODE_WIDTH,
      height: NODE_HEIGHT + 2 * lowestBranch + retryGap,
      retryGap,
    },
  };
}

/**
 * 计算容器首次展示或尺寸变化时的视口。16px 标题缩到 0.72 倍仍约有 12px，
 * 常见笔记本宽度下可以展示含质量闸门的九列。再窄时让问题节点靠左，
 * 用户可平移、缩放或主动选择全览，避免默认把所有文字都缩成缩略图。
 */
export function initialViewport(
  bounds: FlowBounds,
  width: number,
  height: number,
): Viewport {
  const margin = 20;
  const fitWidth = (width - 2 * margin) / bounds.width;
  const zoom = Math.min(
    1.2,
    fitWidth >= 0.72 ? fitWidth : 0.85,
    (height - 32) / bounds.height,
  );
  return {
    zoom,
    x: Math.max(margin, (width - bounds.width * zoom) / 2),
    y: (height - (NODE_HEIGHT + bounds.retryGap) * zoom) / 2,
  };
}
