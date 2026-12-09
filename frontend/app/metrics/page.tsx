"use client";

import {
  AlertCircle,
  BarChart3,
  GitBranch,
  RefreshCw,
  Route,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { describeError, getMetrics } from "@/lib/api";
import type {
  GenerationStats,
  MetricStep,
  MetricsData,
  RagasRun,
} from "@/lib/types";
import { type EChartsOption, useEChart } from "@/lib/use-echart";
import { cn } from "@/lib/utils";

const DIMENSION_LABELS: Record<string, string> = {
  single_hop: "单跳事实",
  multi_hop: "多跳推理",
  exact_code: "精确型号",
  table_figure: "表格图片",
};

const SWITCH_LABELS: Array<[keyof MetricStep["ablation"], string]> = [
  ["enable_dense_recall", "稠密召回"],
  ["enable_sparse_recall", "稀疏召回"],
  ["enable_fusion", "RRF 融合"],
  ["enable_rerank", "BGE 精排"],
  ["enable_query_rewrite", "查询改写"],
  ["enable_hypothetical_document", "HyDE"],
  ["enable_graph_recall", "图谱召回"],
  ["enable_hop_aware_reranking", "按跳精排"],
  ["enable_evidence_completion", "证据链补全"],
  ["enable_graph_score_fusion", "图分融合"],
  ["enable_dynamic_top_k", "动态 Top K"],
  ["enable_iterative_retrieval", "迭代检索"],
  ["enable_self_correction", "自修正"],
];

// 分叉步骤对比的基准。E、F 都是从 D 长出来的，与「时间轴上的上一格」相减
// 会把 E 的效果算成 F 的增益，所以单独指定基准。
const FORK_BASE: Record<string, string> = {
  E_query_rewrite: "D_rerank",
  F_hyde: "D_rerank",
};

export default function MetricsPage() {
  const [data, setData] = useState<MetricsData | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      setData(await getMetrics());
    } catch (cause) {
      setError(describeError(cause));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  if (error) {
    return (
      <div className="mx-auto w-full max-w-3xl px-6 py-10">
        <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
          <AlertCircle className="mt-0.5 size-4 shrink-0" />
          <span>{error}</span>
        </div>
        <Button variant="outline" size="sm" className="mt-4" onClick={() => void load()}>
          <RefreshCw className="size-3.5" />
          重试
        </Button>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="flex flex-1 items-center justify-center text-sm text-muted-foreground">
        正在聚合评测报告…
      </div>
    );
  }

  return <MetricsReport data={data} loading={loading} onRefresh={() => void load()} />;
}

function MetricsReport({
  data,
  loading,
  onRefresh,
}: {
  data: MetricsData;
  loading: boolean;
  onRefresh: () => void;
}) {
  const focus = data.steps.find((step) => step.key === data.focus_key) ?? data.steps.at(-1);
  const baseline = data.steps[0];
  const previous = data.steps.at(-1);
  // 证据完整率从 H 步才开始记录，用第一个有数字的步骤作为对比基准，
  // 否则会拿旧版本的「无此指标」去算出一个假的增长。
  const evidenceBase =
    data.steps.find((step) => step.complete_evidence_5 != null) ?? baseline;
  const multiHopComplete =
    focus?.by_dimension.multi_hop?.complete_evidence_5 ?? null;

  if (!focus) return null;

  return (
    <div className="scrollbar-thin h-full overflow-y-auto">
      <div className="mx-auto w-full max-w-6xl space-y-8 px-4 py-8 sm:px-6">
        <header className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <BarChart3 className="size-3.5" />
              评测看板
            </div>
            <h1 className="mt-1.5 text-2xl font-semibold tracking-tight">指标报告</h1>
            <p className="mt-1 text-sm text-muted-foreground">
              v2.0 至今的检索与生成指标 · {data.questions} 题计分 · 时间轴{" "}
              {data.steps.length} 步
            </p>
          </div>
          <div className="flex items-center gap-2">
            <span className="text-[11px] text-muted-foreground">
              聚合于 {formatTime(data.generated_at)}
            </span>
            <Button variant="outline" size="sm" disabled={loading} onClick={onRefresh}>
              <RefreshCw className={cn("size-3.5", loading && "animate-spin")} />
              刷新
            </Button>
          </div>
        </header>

        <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
          <KpiCard
            label="Recall@5"
            value={focus.recall["5"]}
            suffix="%"
            delta={focus.recall["5"] - baseline.recall["5"]}
            deltaSuffix="pt"
            hint={`相对 ${baseline.label}`}
          />
          <KpiCard
            label="MRR@10"
            value={focus.mrr_at_10}
            digits={4}
            delta={focus.mrr_at_10 - baseline.mrr_at_10}
            hint={`相对 ${baseline.label}`}
          />
          <KpiCard
            label="HitRate@5"
            value={focus.hit_rate_5}
            suffix="%"
            delta={focus.hit_rate_5 - baseline.hit_rate_5}
            deltaSuffix="pt"
            hint={`相对 ${baseline.label}`}
          />
          <KpiCard
            label="证据完整率@5"
            value={focus.complete_evidence_5 ?? 0}
            suffix="%"
            delta={(focus.complete_evidence_5 ?? 0) - (evidenceBase.complete_evidence_5 ?? 0)}
            deltaSuffix="pt"
            hint={
              multiHopComplete == null
                ? `相对 ${evidenceBase.label}`
                : `整体；多跳 ${multiHopComplete}%`
            }
          />
          <KpiCard
            label="P95 检索延迟"
            value={focus.latency.p95}
            suffix="ms"
            delta={focus.latency.p95 - baseline.latency.p95}
            deltaSuffix="ms"
            invertDelta
            hint="精排带来的代价"
          />
        </section>

        <ChartCard
          title="检索指标趋势"
          description="每一步只比上一步多一项技术；A 是换了嵌入口径的重基线，虚线处不可直接比较。"
        >
          <TrendChart steps={data.steps} />
        </ChartCard>

        <div className="grid gap-4 lg:grid-cols-2">
          <ChartCard
            title="逐步增益"
            description="相对上一步的 Recall@5 变化；E、F 均以 D 为基准（它们是分叉，不是串行）。"
          >
            <DeltaChart steps={data.steps} />
          </ChartCard>
          <ChartCard
            title="分维度对比"
            description="当前默认配置与两个历史版本的 Recall@5，按题目维度拆开看是否有退化。"
          >
            <DimensionRadar steps={data.steps} focusKey={data.focus_key} />
          </ChartCard>
        </div>

        <ChartCard
          title="分维度热力图"
          description="纵向是题目维度，横向是版本与消融步骤；颜色越深表示 Recall@5 越高。"
        >
          <DimensionHeatmap steps={data.steps} />
        </ChartCard>

        <div className="grid gap-4 lg:grid-cols-2">
          <ChartCard
            title="检索延迟（对数刻度）"
            description="多路召回与精排都会变慢；F 的 HyDE 要额外过一次 LLM，跨度到 12s，因此用对数轴。横轴只标版本号与字母，完整名称见配置快照表。"
          >
            <LatencyChart steps={data.steps} />
          </ChartCard>
          <ChartCard
            title="生成行为"
            description="dev 集 20 题的回答/拒答分布。v2.1 尚未人工判定，因此不展示正确率。"
          >
            <GenerationPanel generation={data.generation} />
          </ChartCard>
        </div>

        {data.ragas.length > 0 && <RagasPanel runs={data.ragas} />}

        <ConfigurationTable steps={data.steps} />

        <CoveragePanel steps={data.steps} />

        <RoadmapPanel data={data} />

        {previous && previous.key !== focus.key && (
          <p className="pb-2 text-[11px] text-muted-foreground">
            最近一次归档的步骤是 {previous.label}；生产默认配置为 {focus.label}。
          </p>
        )}
      </div>
    </div>
  );
}

function KpiCard({
  label,
  value,
  suffix = "",
  digits = 1,
  delta,
  deltaSuffix = "",
  invertDelta = false,
  hint,
}: {
  label: string;
  value: number;
  suffix?: string;
  digits?: number;
  delta: number;
  deltaSuffix?: string;
  invertDelta?: boolean;
  hint: string;
}) {
  const rounded = Number(delta.toFixed(digits + 1));
  // 延迟是「越低越好」，正增量要显示成负面颜色。
  const good = invertDelta ? rounded < 0 : rounded > 0;
  return (
    <Card className="rounded-2xl border-border shadow-none">
      <CardContent className="p-4">
        <p className="text-xs text-muted-foreground">{label}</p>
        <p className="mt-2 text-2xl font-semibold tabular-nums tracking-tight">
          {value.toFixed(digits)}
          <span className="ml-0.5 text-sm font-normal text-muted-foreground">{suffix}</span>
        </p>
        <p
          className={cn(
            "mt-1 text-[11px] tabular-nums",
            rounded === 0
              ? "text-muted-foreground"
              : good
                ? "text-emerald-600"
                : "text-rose-600",
          )}
        >
          {rounded > 0 ? "+" : ""}
          {rounded.toFixed(digits)}
          {deltaSuffix} · {hint}
        </p>
      </CardContent>
    </Card>
  );
}

function ChartCard({
  title,
  description,
  children,
}: {
  title: string;
  description: string;
  children: React.ReactNode;
}) {
  return (
    <Card className="rounded-2xl border-border shadow-none">
      <CardContent className="p-4 sm:p-5">
        <h2 className="text-sm font-medium">{title}</h2>
        <p className="mt-1 text-[11px] leading-5 text-muted-foreground">{description}</p>
        <div className="mt-3">{children}</div>
      </CardContent>
    </Card>
  );
}

function TrendChart({ steps }: { steps: MetricStep[] }) {
  const option = useMemo<EChartsOption>(() => {
    const rebaseline = steps.find((step) => step.rebaseline);
    return {
      grid: { left: 4, right: 12, top: 34, bottom: 4, containLabel: true },
      tooltip: {
        trigger: "axis",
        valueFormatter: (value: number | string) =>
          `${Number(value).toFixed(1)}%`,
      },
      legend: { top: 0, itemWidth: 10, itemHeight: 10, textStyle: { fontSize: 11 } },
      xAxis: {
        type: "category",
        data: steps.map((step) => step.label),
        axisLabel: { fontSize: 10, interval: 0, width: 78, overflow: "break" },
        axisTick: { alignWithLabel: true },
      },
      yAxis: {
        type: "value",
        max: 100,
        axisLabel: { formatter: "{value}%", fontSize: 10 },
        splitLine: { lineStyle: { color: "#f1f1f1" } },
      },
      series: [
        lineSeries("Recall@5", steps.map((step) => step.recall["5"]), "#111827", true, rebaseline?.label),
        lineSeries("Recall@3", steps.map((step) => step.recall["3"]), "#2563eb"),
        lineSeries("Recall@1", steps.map((step) => step.recall["1"]), "#93c5fd"),
        lineSeries("MRR@10 ×100", steps.map((step) => step.mrr_at_10 * 100), "#f59e0b"),
        lineSeries("HitRate@5", steps.map((step) => step.hit_rate_5), "#10b981"),
      ],
    };
  }, [steps]);
  const ref = useEChart(option);
  return <div ref={ref} className="h-[320px] w-full" />;
}

function lineSeries(
  name: string,
  data: number[],
  color: string,
  withMark = false,
  rebaselineLabel?: string,
) {
  return {
    name,
    type: "line" as const,
    smooth: false,
    symbol: "circle",
    symbolSize: 6,
    data,
    lineStyle: { width: 2, color },
    itemStyle: { color },
    markLine:
      withMark && rebaselineLabel
        ? {
            silent: true,
            symbol: "none",
            data: [{ xAxis: rebaselineLabel }],
            lineStyle: { color: "#9ca3af", type: "dashed" as const },
            label: {
              formatter: "口径切换",
              fontSize: 10,
              color: "#6b7280",
              position: "insideEndTop" as const,
              // 分类轴上的 markLine 标签默认竖排，会顶出画布。
              rotate: 0,
            },
          }
        : undefined,
  };
}

function shortLabel(label: string): string {
  // 卡片内宽度有限，X 轴只留版本号/字母；完整名称放在 tooltip 里。
  return label.split("·")[0].trim();
}

function DeltaChart({ steps }: { steps: MetricStep[] }) {
  const option = useMemo<EChartsOption>(() => {
    const byKey = new Map(steps.map((step) => [step.key, step]));
    const labels: string[] = [];
    const deltas: Array<{ value: number; itemStyle: { color: string } }> = [];
    steps.forEach((step, index) => {
      const baseKey = FORK_BASE[step.key] ?? steps[index - 1]?.key;
      const base = baseKey ? byKey.get(baseKey) : undefined;
      if (!base) return;
      const delta = Number((step.recall["5"] - base.recall["5"]).toFixed(2));
      labels.push(shortLabel(step.label));
      deltas.push({
        value: delta,
        itemStyle: { color: delta >= 0 ? "#10b981" : "#f43f5e" },
      });
    });
    return {
      grid: { left: 4, right: 12, top: 16, bottom: 4, containLabel: true },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        valueFormatter: (value: number | string) =>
          `${Number(value) > 0 ? "+" : ""}${Number(value).toFixed(2)} pt`,
      },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { fontSize: 11 },
      },
      yAxis: {
        type: "value",
        axisLabel: { formatter: "{value}", fontSize: 10 },
        splitLine: { lineStyle: { color: "#f1f1f1" } },
      },
      series: [
        {
          type: "bar",
          barMaxWidth: 26,
          data: deltas,
          label: {
            show: true,
            position: "top",
            fontSize: 10,
            formatter: (params: { value?: unknown }) => {
              const value = Number(params.value ?? 0);
              return `${value > 0 ? "+" : ""}${value.toFixed(1)}`;
            },
          },
        },
      ],
    };
  }, [steps]);
  const ref = useEChart(option);
  return <div ref={ref} className="h-[300px] w-full" />;
}

function DimensionRadar({
  steps,
  focusKey,
}: {
  steps: MetricStep[];
  focusKey: string;
}) {
  const option = useMemo<EChartsOption>(() => {
    const focus = steps.find((step) => step.key === focusKey) ?? steps.at(-1);
    if (!focus) return {};
    const dimensions = Object.keys(focus.by_dimension).filter(
      (dimension) => (focus.by_dimension[dimension].evaluated ?? 0) > 0,
    );
    const candidates = [focusKey, "v2_1", "v2_0"]
      .map((key) => steps.find((step) => step.key === key))
      .filter((step): step is MetricStep => Boolean(step));
    return {
      tooltip: { trigger: "item" },
      legend: { top: 0, itemWidth: 10, itemHeight: 10, textStyle: { fontSize: 11 } },
      radar: {
        radius: "55%",
        center: ["50%", "56%"],
        // 轴名放在图形外侧，需要留出距画布顶部的空间，否则「单跳事实」会被裁掉。
        nameGap: 6,
        indicator: dimensions.map((dimension) => ({
          name: DIMENSION_LABELS[dimension] ?? dimension,
          max: 100,
        })),
        axisName: { fontSize: 11, color: "#52525b" },
        splitLine: { lineStyle: { color: "#ececec" } },
        splitArea: { areaStyle: { color: ["#ffffff", "#fafafa"] } },
      },
      series: [
        {
          type: "radar",
          symbolSize: 4,
          data: candidates.map((step) => ({
            name: step.label,
            value: dimensions.map((dimension) => step.by_dimension[dimension]?.recall_5 ?? 0),
            lineStyle: { width: step.key === focusKey ? 2 : 1.2 },
            areaStyle: { opacity: step.key === focusKey ? 0.12 : 0.04 },
          })),
        },
      ],
    };
  }, [steps, focusKey]);
  const ref = useEChart(option);
  return <div ref={ref} className="h-[300px] w-full" />;
}

function DimensionHeatmap({ steps }: { steps: MetricStep[] }) {
  const option = useMemo<EChartsOption>(() => {
    const dimensions = Object.keys(DIMENSION_LABELS).filter((dimension) =>
      steps.some((step) => (step.by_dimension[dimension]?.evaluated ?? 0) > 0),
    );
    const values: Array<[number, number, number]> = [];
    dimensions.forEach((dimension, y) => {
      steps.forEach((step, x) => {
        const metrics = step.by_dimension[dimension];
        if (metrics?.evaluated) values.push([x, y, metrics.recall_5 ?? 0]);
      });
    });
    return {
      grid: { left: 4, right: 12, top: 8, bottom: 40, containLabel: true },
      tooltip: {
        formatter: (params: { value?: unknown }) => {
          const [x, y, value] = params.value as [number, number, number];
          return `${steps[x]?.label ?? ""}<br/>${
            DIMENSION_LABELS[dimensions[y]] ?? dimensions[y]
          }：Recall@5 ${value}%`;
        },
      },
      xAxis: {
        type: "category",
        data: steps.map((step) => step.label),
        axisLabel: { fontSize: 10, interval: 0, width: 70, overflow: "break" },
        splitArea: { show: true },
      },
      yAxis: {
        type: "category",
        data: dimensions.map((dimension) => DIMENSION_LABELS[dimension] ?? dimension),
        axisLabel: { fontSize: 11 },
        splitArea: { show: true },
      },
      visualMap: {
        min: 0,
        max: 100,
        orient: "horizontal",
        left: "center",
        bottom: 0,
        itemWidth: 10,
        itemHeight: 80,
        textStyle: { fontSize: 10 },
        inRange: { color: ["#f4f4f5", "#bfdbfe", "#1d4ed8"] },
      },
      series: [
        {
          type: "heatmap",
          data: values,
          label: {
            show: true,
            fontSize: 10,
            formatter: (params: { value?: unknown }) => {
              const value = Number((params.value as [number, number, number])[2]);
              return value ? value.toFixed(0) : "—";
            },
          },
          itemStyle: { borderColor: "#ffffff", borderWidth: 2 },
        },
      ],
    };
  }, [steps]);
  const ref = useEChart(option);
  return <div ref={ref} className="h-[260px] w-full" />;
}

function LatencyChart({ steps }: { steps: MetricStep[] }) {
  const option = useMemo<EChartsOption>(
    () => ({
      grid: { left: 4, right: 12, top: 30, bottom: 4, containLabel: true },
      tooltip: {
        trigger: "axis",
        valueFormatter: (value: number | string) =>
          `${Number(value).toFixed(1)} ms`,
      },
      legend: { top: 0, itemWidth: 10, itemHeight: 10, textStyle: { fontSize: 11 } },
      xAxis: {
        type: "category",
        data: steps.map((step) => step.label),
        // 这张图在双列布局里只有半宽，8 个完整名称换行后会互相压住；
        // 只截取版本号/字母，完整名称仍保留在 tooltip 的分类名里。
        axisLabel: {
          fontSize: 10,
          interval: 0,
          formatter: (value: string) => shortLabel(value),
        },
      },
      yAxis: {
        // 从 42ms 到 12.7s 跨三个数量级，线性轴会把早期版本压成一条线。
        // 对数轴只影响读图直觉，具体数值仍由 tooltip 精确给出。
        type: "log",
        min: 10,
        axisLabel: { formatter: "{value}ms", fontSize: 10 },
        splitLine: { lineStyle: { color: "#f1f1f1" } },
      },
      series: [
        {
          name: "平均",
          type: "line",
          symbol: "circle",
          symbolSize: 5,
          data: steps.map((step) => step.latency.mean),
          lineStyle: { width: 2, color: "#111827" },
          itemStyle: { color: "#111827" },
        },
        {
          name: "P95",
          type: "line",
          symbol: "circle",
          symbolSize: 5,
          data: steps.map((step) => step.latency.p95),
          lineStyle: { width: 2, color: "#a1a1aa" },
          itemStyle: { color: "#a1a1aa" },
        },
      ],
    }),
    [steps],
  );
  const ref = useEChart(option);
  return <div ref={ref} className="h-[280px] w-full" />;
}

function GenerationPanel({ generation }: { generation: GenerationStats[] }) {
  const option = useMemo<EChartsOption>(
    () => ({
      grid: { left: 4, right: 16, top: 26, bottom: 4, containLabel: true },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { top: 0, itemWidth: 10, itemHeight: 10, textStyle: { fontSize: 11 } },
      xAxis: { type: "value", max: 20, axisLabel: { fontSize: 10 } },
      yAxis: {
        type: "category",
        data: generation.map((item) => item.label),
        axisLabel: { fontSize: 11 },
      },
      series: [
        {
          name: "回答",
          type: "bar",
          stack: "total",
          barMaxWidth: 18,
          data: generation.map((item) => item.answered),
          itemStyle: { color: "#111827" },
        },
        {
          name: "拒答",
          type: "bar",
          stack: "total",
          barMaxWidth: 18,
          data: generation.map((item) => item.refused),
          itemStyle: { color: "#e4e4e7" },
        },
      ],
    }),
    [generation],
  );
  const ref = useEChart(option);
  const reviewed = generation.find((item) => item.reviewed);

  return (
    <div className="space-y-3">
      <div ref={ref} className="h-[180px] w-full" />
      <div className="grid gap-2 sm:grid-cols-2">
        {generation.map((item) => (
          <div key={item.key} className="rounded-xl border border-border p-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium">{item.label}</span>
              <Badge variant={item.reviewed ? "secondary" : "outline"} className="text-[10px]">
                {item.reviewed ? "已人工判定" : "待复核"}
              </Badge>
            </div>
            <p className="mt-1.5 text-[11px] text-muted-foreground">
              拒答率 {item.refusal_rate}% · 平均 {item.avg_latency_ms}ms · 平均引用{" "}
              {item.avg_citations} 条
            </p>
            {item.reviewed && (
              <p className="mt-1 text-[11px] text-muted-foreground">
                {Object.entries(item.judgements)
                  .map(([judgement, count]) => `${judgement} ${count}`)
                  .join(" · ")}
              </p>
            )}
          </div>
        ))}
      </div>
      {reviewed && (
        <p className="text-[11px] text-muted-foreground">
          v2.0 正确率{" "}
          {(
            ((reviewed.judgements["正确"] ?? 0) / Math.max(reviewed.total, 1)) *
            100
          ).toFixed(1)}
          %（含部分正确{" "}
          {(
            (((reviewed.judgements["正确"] ?? 0) + (reviewed.judgements["部分正确"] ?? 0)) /
              Math.max(reviewed.total, 1)) *
            100
          ).toFixed(1)}
          %）。v2.1 需人工复核后才能比较，不能用回答率代替正确率。
        </p>
      )}
    </div>
  );
}

const RAGAS_METRICS: Array<[string, string]> = [
  ["faithfulness", "忠实度"],
  ["answer_relevancy", "答案相关性"],
  ["context_precision", "上下文精确率"],
  ["context_recall", "上下文召回率"],
];

function RagasPanel({ runs }: { runs: RagasRun[] }) {
  const latest = runs.at(-1);
  if (!latest) return null;
  return (
    <Card className="rounded-2xl border-border shadow-none">
      <CardContent className="p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-medium">RAGAS 生成质量</h2>
          <Badge variant="outline" className="text-[10px]">
            {latest.split} · {latest.questions} 题 · 裁判 {latest.judge_model}
          </Badge>
        </div>
        <p className="mt-1 text-[11px] leading-5 text-muted-foreground">
          计量「答得好不好」，与上面的 Recall 互补。拒答题不进入忠实度与相关性的分母——拒答文案恒为忠实，算进去会掩盖真正的幻觉；拒答率单独统计。
        </p>

        <div className="mt-4 grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
          {RAGAS_METRICS.map(([key, label]) => {
            const metric = latest.metrics[key];
            return (
              <div key={key} className="rounded-xl border border-border p-3">
                <p className="text-[11px] text-muted-foreground">{label}</p>
                <p className="mt-1 text-xl font-semibold tabular-nums tracking-tight">
                  {(metric?.mean ?? 0).toFixed(1)}
                  <span className="ml-0.5 text-xs font-normal text-muted-foreground">%</span>
                </p>
                <p className="mt-0.5 text-[10px] text-muted-foreground">
                  {metric?.scored ?? 0} 题计分 · {metric?.skipped ?? 0} 题跳过
                </p>
              </div>
            );
          })}
          <div className="rounded-xl border border-border p-3">
            <p className="text-[11px] text-muted-foreground">out_of_scope 拒答率</p>
            <p className="mt-1 text-xl font-semibold tabular-nums tracking-tight">
              {latest.refusal.out_of_scope_rate.toFixed(1)}
              <span className="ml-0.5 text-xs font-normal text-muted-foreground">%</span>
            </p>
            <p className="mt-0.5 text-[10px] text-muted-foreground">
              {latest.refusal.out_of_scope_questions} 题 · 整体拒答 {latest.refusal.rate.toFixed(1)}%
            </p>
          </div>
        </div>

        <div className="mt-4">
          <RagasTrend runs={runs} />
        </div>

        <div className="scrollbar-thin mt-2 -mx-1 overflow-x-auto px-1">
          <table className="w-full min-w-[980px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-border text-[11px] text-muted-foreground">
                <th className="py-2 pr-3 font-medium">轮次</th>
                <th className="py-2 pr-3 font-medium">改动</th>
                {RAGAS_METRICS.map(([key, label]) => (
                  <th key={key} className="py-2 pr-3 font-medium">
                    {label}
                  </th>
                ))}
                <th className="py-2 pr-3 font-medium">out_of_scope 拒答</th>
                <th className="py-2 pr-3 font-medium">作答 / 拒答</th>
                <th className="py-2 pr-3 font-medium">P95 延迟</th>
                <th className="py-2 font-medium">上下文条数</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => (
                <tr key={run.key} className="border-b border-border/60 last:border-0">
                  <td className="py-2.5 pr-3">
                    <span className="font-medium">{run.tag}</span>
                    <span className="ml-1.5 text-[10px] text-muted-foreground">
                      {run.split}
                    </span>
                  </td>
                  <td className="max-w-[240px] py-2.5 pr-3 text-muted-foreground">
                    {run.change || "基线"}
                  </td>
                  {RAGAS_METRICS.map(([key]) => {
                    const metric = run.metrics[key];
                    return (
                      <td key={key} className="py-2.5 pr-3 tabular-nums">
                        {(metric?.mean ?? 0).toFixed(1)}%
                      </td>
                    );
                  })}
                  <td className="py-2.5 pr-3 tabular-nums">
                    {run.refusal.out_of_scope_rate.toFixed(1)}%
                  </td>
                  <td className="py-2.5 pr-3 tabular-nums text-muted-foreground">
                    {run.answered} / {run.refused}
                    {run.errors > 0 && (
                      <span className="ml-1 text-rose-600">（失败 {run.errors}）</span>
                    )}
                  </td>
                  <td className="py-2.5 pr-3 tabular-nums text-muted-foreground">
                    {run.latency_p95_ms.toFixed(0)}ms
                  </td>
                  <td className="py-2.5 tabular-nums text-muted-foreground">
                    {run.context_top_k}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-2 text-[11px] text-muted-foreground">
          指标差异必须和配置一起看：Prompt 哈希 {latest.system_prompt_sha1} ·
          指纹 {latest.config_fingerprint}。改 Prompt 或上下文条数都会改变分数，
          只看数字无法归因。
        </p>
      </CardContent>
    </Card>
  );
}

function RagasTrend({ runs }: { runs: RagasRun[] }) {
  const option = useMemo<EChartsOption>(() => {
    const colors: Record<string, string> = {
      faithfulness: "#111827",
      answer_relevancy: "#2563eb",
      context_precision: "#f59e0b",
      context_recall: "#10b981",
    };
    return {
      grid: { left: 4, right: 12, top: 34, bottom: 4, containLabel: true },
      tooltip: {
        trigger: "axis",
        valueFormatter: (value: number | string) => `${Number(value).toFixed(1)}%`,
      },
      legend: { top: 0, itemWidth: 10, itemHeight: 10, textStyle: { fontSize: 11 } },
      xAxis: {
        type: "category",
        data: runs.map((run) => run.tag),
        axisLabel: { fontSize: 10, interval: 0 },
      },
      yAxis: {
        type: "value",
        max: 100,
        axisLabel: { formatter: "{value}%", fontSize: 10 },
        splitLine: { lineStyle: { color: "#f1f1f1" } },
      },
      series: RAGAS_METRICS.map(([key, label]) => ({
        name: label,
        type: "line" as const,
        symbol: "circle",
        symbolSize: 6,
        data: runs.map((run) => run.metrics[key]?.mean ?? 0),
        lineStyle: { width: 2, color: colors[key] },
        itemStyle: { color: colors[key] },
      })),
    };
  }, [runs]);
  const ref = useEChart(option);
  return <div ref={ref} className="h-[260px] w-full" />;
}

function ConfigurationTable({ steps }: { steps: MetricStep[] }) {
  return (
    <Card className="rounded-2xl border-border shadow-none">
      <CardContent className="p-4 sm:p-5">
        <h2 className="text-sm font-medium">配置快照</h2>
        <p className="mt-1 text-[11px] text-muted-foreground">
          指标必须和配置一起看：同样的数字，开关不同就不是同一件事。
        </p>
        <div className="scrollbar-thin mt-3 -mx-1 overflow-x-auto px-1">
          <table className="w-full min-w-[880px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-border text-[11px] text-muted-foreground">
                <th className="py-2 pr-3 font-medium">步骤</th>
                <th className="py-2 pr-3 font-medium">组合</th>
                <th className="py-2 pr-3 font-medium">解析 / 切片</th>
                <th className="py-2 pr-3 font-medium">开启的开关</th>
                <th className="py-2 font-medium">指纹</th>
              </tr>
            </thead>
            <tbody>
              {steps.map((step) => (
                <tr key={step.key} className="border-b border-border/60 last:border-0">
                  <td className="py-2.5 pr-3">
                    <span className={cn("font-medium", step.focus && "text-foreground")}>
                      {step.label}
                    </span>
                    {step.rebaseline && (
                      <Badge variant="outline" className="ml-1.5 text-[9px]">
                        重基线
                      </Badge>
                    )}
                  </td>
                  <td className="py-2.5 pr-3 text-muted-foreground">{step.config}</td>
                  <td className="py-2.5 pr-3 text-muted-foreground tabular-nums">
                    {step.pipeline.parser} · {step.pipeline.chunk_strategy}{" "}
                    {step.pipeline.chunk_size}/{step.pipeline.chunk_overlap}
                  </td>
                  <td className="py-2.5 pr-3">
                    <div className="flex flex-wrap gap-1">
                      {SWITCH_LABELS.filter(([key]) => step.ablation[key]).map(
                        ([key, label]) => (
                          <span
                            key={key}
                            className="rounded-md bg-black/[0.05] px-1.5 py-0.5 text-[10px] text-foreground/80"
                          >
                            {label}
                          </span>
                        ),
                      )}
                    </div>
                  </td>
                  <td className="py-2.5 font-mono text-[10px] text-muted-foreground">
                    {step.config_fingerprint}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}

function CoveragePanel({ steps }: { steps: MetricStep[] }) {
  const rows = steps.filter(
    (step) => step.annotation_gaps.length > 0 || step.skipped_no_gold > 0,
  );
  return (
    <Card className="rounded-2xl border-border shadow-none">
      <CardContent className="p-4 sm:p-5">
        <h2 className="text-sm font-medium">覆盖缺口</h2>
        <p className="mt-1 text-[11px] text-muted-foreground">
          有证据但索引没覆盖的题目不计分；不理解这一点会把「分母变了」误读成「指标变了」。
        </p>
        {rows.length === 0 ? (
          <p className="mt-3 text-xs text-muted-foreground">当前所有步骤都没有缺口。</p>
        ) : (
          <ul className="mt-3 space-y-1.5 text-xs">
            {rows.map((step) => (
              <li key={step.key} className="flex flex-wrap items-center gap-2">
                <span className="font-medium">{step.label}</span>
                <span className="text-muted-foreground">
                  未计分 {step.skipped_no_gold} 题
                </span>
                {step.annotation_gaps.map((gap, index) => (
                  <Badge key={index} variant="outline" className="text-[10px]">
                    {String(gap.id ?? "未知题号")} ·{" "}
                    {String(gap.status ?? gap.reason ?? "evidence_not_indexed")}
                  </Badge>
                ))}
              </li>
            ))}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}

function RoadmapPanel({ data }: { data: MetricsData }) {
  return (
    <Card className="rounded-2xl border-border shadow-none">
      <CardContent className="p-4 sm:p-5">
        <div className="flex items-center gap-2">
          <Route className="size-4 text-muted-foreground" />
          <h2 className="text-sm font-medium">后续路线</h2>
        </div>
        <p className="mt-1 text-[11px] text-muted-foreground">
          未评测的阶段只登记计划，不预填任何指标 —— 没有跑过就没有数字。
        </p>
        <div className="mt-3 grid gap-3 sm:grid-cols-2">
          {data.roadmap.length === 0 && (
            <p className="text-xs text-muted-foreground">
              所有计划中的评测技术均已落地。下一阶段转入容器化与文档收尾，不再产生新指标。
            </p>
          )}
          {data.roadmap.map((item) => (
            <div key={item.key} className="rounded-xl border border-dashed border-border p-3">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-xs font-medium">
                  <GitBranch className="size-3.5" />
                  {item.label}
                </span>
                <Badge variant="outline" className="text-[10px]">
                  {item.stage} · 计划中
                </Badge>
              </div>
              <p className="mt-1.5 text-[11px] leading-5 text-muted-foreground">{item.note}</p>
              <code className="mt-1 inline-block rounded bg-black/[0.04] px-1.5 py-0.5 text-[10px]">
                {item.switch}
              </code>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

function formatTime(value: string): string {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("zh-CN", { hour12: false });
}