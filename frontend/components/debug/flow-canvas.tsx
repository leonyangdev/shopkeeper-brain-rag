"use client";

import "@xyflow/react/dist/style.css";

import {
  Background,
  Controls,
  Handle,
  Position,
  ReactFlow,
  useReactFlow,
  useViewportStore,
  type NodeProps,
} from "@xyflow/react";
import { AlertCircle, CheckCircle2, Circle, Loader2 } from "lucide-react";
import { useEffectEvent, useLayoutEffect } from "react";

import {
  initialViewport,
  type FlowBounds,
  type FlowGraph,
  type NodeKey,
  type NodeStatus,
  type StageNode,
} from "@/components/debug/flow-graph";
import { cn, formatDuration } from "@/lib/utils";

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

function StageNodeView({ id, data }: NodeProps<StageNode>) {
  return (
    <div
      className={cn(
        "flex h-full w-full cursor-pointer flex-col justify-center gap-1.5 rounded-xl border bg-card px-2.5 shadow-xs transition-colors hover:border-foreground/40",
        // 走到的节点用更强的边框标出，配合点亮后的连线形成一条可见的路线。
        data.status === "running" &&
          "border-foreground ring-4 ring-foreground/10",
        data.status === "done" && "border-foreground/35",
        data.status === "error" && "border-rose-300 ring-4 ring-rose-500/10",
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
        <span className="text-base font-semibold whitespace-nowrap">{data.title}</span>
      </div>
      <p className="truncate text-[13px] text-muted-foreground" title={data.subtitle}>
        {data.subtitle}
      </p>
      {data.metric && (
        <div className="flex items-center justify-between gap-1 text-xs tabular-nums text-muted-foreground">
          <span className="truncate" title={data.metric}>{data.metric}</span>
          {data.elapsedMs !== undefined && (
            <span className="shrink-0">{formatDuration(data.elapsedMs)}</span>
          )}
        </div>
      )}
      <Handle
        type="source"
        position={Position.Right}
        className="!size-1.5 !border-0 !bg-foreground/30"
      />
      {(id === "query" || id === "evaluate") && (
        <Handle
          id="retry"
          type={id === "query" ? "target" : "source"}
          position={Position.Bottom}
          className="opacity-0!"
        />
      )}
    </div>
  );
}

// nodeTypes 必须是稳定引用：每次渲染新建对象会让 React Flow 重建所有节点。
const nodeTypes = { stage: StageNodeView };

/**
 * 只在容器或布局尺寸变化时对齐画布。流式推送会频繁更新节点状态，
 * 若每帧都重新适配，使用者刚放大的图谱召回节点会被不断拉回原位。
 */
function FlowViewport({ bounds }: { bounds: FlowBounds }) {
  const width = useViewportStore((state) => state.width);
  const height = useViewportStore((state) => state.height);
  const { setViewport, viewportInitialized } = useReactFlow();
  const align = useEffectEvent(() => {
    void setViewport(initialViewport(bounds, width, height));
  });
  useLayoutEffect(() => {
    if (viewportInitialized && width && height) align();
  }, [viewportInitialized, width, height, bounds.width, bounds.height, bounds.retryGap]);
  return null;
}

export function FlowCanvas({
  graph,
  onSelect,
}: {
  graph: FlowGraph;
  onSelect: (key: NodeKey) => void;
}) {
  return (
    <ReactFlow
      nodes={graph.nodes}
      edges={graph.edges}
      nodeTypes={nodeTypes}
      minZoom={0.15}
      maxZoom={1.6}
      nodesDraggable={false}
      nodesConnectable={false}
      edgesFocusable={false}
      edgesReconnectable={false}
      onNodeClick={(_, node) => onSelect(node.id as NodeKey)}
      className="h-full w-full"
    >
      <FlowViewport bounds={graph.bounds} />
      <Background gap={22} size={1} className="!bg-background" />
      <Controls showInteractive={false} fitViewOptions={{ padding: 0.12 }} />
    </ReactFlow>
  );
}
