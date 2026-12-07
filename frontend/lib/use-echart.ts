"use client";

import {
  BarChart,
  HeatmapChart,
  LineChart,
  PieChart,
  RadarChart,
} from "echarts/charts";
import {
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  RadarComponent,
  TitleComponent,
  TooltipComponent,
  VisualMapComponent,
} from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { useEffect, useRef } from "react";

/**
 * ECharts 的 React 绑定。
 *
 * 为什么按需注册而不是 `import * as echarts from "echarts"` 后直接 init：
 * 完整包会把地图、3D 等用不到的图表一起打进 bundle。这里显式列出用到的
 * 图表与组件，学习成本只多一行，产物能小很多。
 *
 * 为什么自己写而不用 echarts-for-react：那个库的封装把 resize、dispose
 * 藏在内部，出问题不好查；这个页面只有 5 种图，20 行 hook 足够，还能
 * 顺手用 ResizeObserver 处理侧边栏展开时的尺寸变化。
 */
echarts.use([
  BarChart,
  HeatmapChart,
  LineChart,
  PieChart,
  RadarChart,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  RadarComponent,
  TitleComponent,
  TooltipComponent,
  VisualMapComponent,
  CanvasRenderer,
]);

export type EChartsOption = echarts.EChartsCoreOption;

export function useEChart(option: EChartsOption) {
  const container = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!container.current) return;
    const instance = echarts.init(container.current);
    chart.current = instance;
    // 窗口缩放、侧边栏折叠都会改变容器宽度，Canvas 不会自动跟随。
    const observer = new ResizeObserver(() => instance.resize());
    observer.observe(container.current);
    return () => {
      observer.disconnect();
      instance.dispose();
      chart.current = null;
    };
  }, []);

  useEffect(() => {
    // notMerge: 系列数量会随时间轴数据变化，合并旧配置会残留已经删掉的系列。
    chart.current?.setOption(option, { notMerge: true });
  }, [option]);

  return container;
}