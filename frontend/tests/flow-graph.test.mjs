/**
 * 用 Node 内置测试器直接检查画布的几何约束，避免用一张截图锁死像素值。
 * 测试只构造开关和阶段进度，不读取真实评测题，也无需启动检索服务。
 */
import assert from "node:assert/strict";
import test from "node:test";

import { buildFlowGraph, initialViewport } from "../components/debug/flow-graph.ts";
import { DEFAULT_ABLATION } from "../lib/types.ts";

const input = {
  switches: DEFAULT_ABLATION,
  generate: true,
  question: "如何导出数据？",
  running: false,
  failed: false,
  doneKeys: [],
  metrics: {},
  activeKey: null,
};

const recallIds = ["dense", "sparse", "graphRecall"];

test("所有影响列数的开关组合都保持单行主线，平行分支不重叠", () => {
  const flags = [
    "enable_dense_recall", "enable_sparse_recall", "enable_graph_recall",
    "enable_fusion", "enable_rerank", "enable_self_correction",
  ];
  // 遍历六个开关和「生成答案」的笛卡尔积，包含用户暂时关掉所有召回的编辑态。
  for (let mask = 0; mask < 2 ** flags.length; mask++) {
    const switches = { ...DEFAULT_ABLATION };
    flags.forEach((flag, bit) => { switches[flag] = Boolean(mask & (1 << bit)); });
    for (const generate of [true, false]) {
      const { nodes, edges } = buildFlowGraph({ ...input, switches, generate });
      const byId = new Map(nodes.map((node) => [node.id, node]));
      const branches = nodes.filter((node) => recallIds.includes(node.id));
      assert.equal(branches.length, flags.slice(0, 3).filter((key) => switches[key]).length);
      assert.equal(byId.has("fusion"), switches.enable_fusion && branches.length > 1);
      assert.equal(byId.has("generation"), generate);
      assert.equal(byId.has("evaluate"), switches.enable_self_correction);
      assert.equal(byId.has("graph"), switches.enable_graph_recall);
      assert.equal(byId.has("rerank"), switches.enable_rerank);
      for (const node of nodes) {
        if (!recallIds.includes(node.id)) assert.equal(node.position.y, 0);
      }
      assert.equal(branches.reduce((sum, node) => sum + node.position.y, 0), 0);
      for (let i = 1; i < branches.length; i++) {
        const previous = branches[i - 1];
        assert.equal(previous.position.x, branches[i].position.x);
        assert.ok(previous.position.y + previous.height < branches[i].position.y);
      }
      for (const edge of edges) {
        const from = byId.get(edge.source);
        const to = byId.get(edge.target);
        if (edge.id === "evaluate-query") {
          assert.equal(edge.sourceHandle, "retry");
          assert.equal(edge.targetHandle, "retry");
          assert.ok(edge.pathOptions.offset > Math.max(...nodes.map((node) => node.position.y)));
        } else {
          assert.ok(from.position.x + from.width < to.position.x);
        }
      }
    }
  }
});

test("自修正和生成同时打开时笔记本能看到整条链路，窄屏能看清起点", () => {
  const { nodes, bounds } = buildFlowGraph({
    ...input,
    switches: { ...input.switches, enable_self_correction: true },
  });
  // 1280px 笔记本减去 260px 侧栏。不能只看节点是否共线，末端还要在可视区内。
  const width = 1280 - 260;
  const height = 360;
  const { x, y, zoom } = initialViewport(bounds, width, height);
  for (const node of nodes) {
    assert.ok(x + node.position.x * zoom >= 0);
    assert.ok(x + (node.position.x + node.width) * zoom <= width);
    assert.ok(y + node.position.y * zoom >= 0);
    assert.ok(y + (node.position.y + node.height + bounds.retryGap) * zoom <= height);
  }
  const phone = initialViewport(bounds, 360, height);
  assert.ok(phone.x > 0 && phone.x + nodes[0].width * phone.zoom < 360);
  assert.ok(phone.zoom >= zoom);
});

test("三路召回同时点亮，名次更新和自修正重试不会改变布局", () => {
  const request = { ...input, switches: { ...input.switches, enable_self_correction: true } };
  const idle = buildFlowGraph(request);
  const active = buildFlowGraph({
    ...request,
    running: true,
    doneKeys: ["question", "query"],
    metrics: { query: { metric: "原样检索", elapsedMs: 23 } },
    attempt: 2,
  });
  assert.deepEqual(active.nextGroup, recallIds);
  assert.deepEqual(
    active.nodes.filter((node) => node.data.status === "running").map((node) => node.id),
    recallIds,
  );
  assert.deepEqual(active.bounds, idle.bounds);
  assert.deepEqual(active.nodes.map((node) => node.position), idle.nodes.map((node) => node.position));
  assert.equal(active.edges.find((edge) => edge.id === "evaluate-query").animated, true);
});
