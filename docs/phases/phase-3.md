# 阶段 3 · 检索增强与消融实验（总览）

阶段 3 的目标不是「把功能堆上去」，而是**用真实检索指标回答每一项技术到底值不值**。本阶段完成 5 项增强、1 次索引回填、2 个基础设施修复（MPS 推理串行锁、CPU 查询嵌入 + ef=512），并跑完 A~F 六组单变量消融。

> 本文所有数字来自 67 道可比题（v2.0 与 v2.1 共同计分题）。`out_of_scope` 没有黄金 chunk，不参与检索指标。原始报告与绘图数据见文末「交付物」。

## 1. 技术版本时间线

先给结论：**B/C/D 依次在上一组基础上只多开一项，前面的能力全部保留；E/F 都以 D 为共同对照，各自只多开一项**。E 与 F 是平行关系，不是串联。

| 组 | 累计公式 | 实际启用的能力 | 相对上一组新增 |
|---|---|---|---|
| A | A | 稠密召回 | 基线 |
| B | **A + 稀疏召回** | 稠密 + 稀疏，按名次交错 | + 稀疏召回 |
| C | **B + RRF 融合** | 稠密 + 稀疏 + RRF | + RRF 融合 |
| D | **C + BGE 精排** | 稠密 + 稀疏 + RRF + 精排 | + BGE 精排 |
| E | **D + 查询改写** | D + LLM 查询改写 | + 查询改写（与 F 平行） |
| F | **D + HyDE** | D + HyDE | + HyDE（与 E 平行） |

> 读法：`B = A + 稀疏召回` 表示 **B 组仍然开启 A 的稠密召回**，只是在 A 上增加稀疏召回；不是「B 组只做稀疏召回」。同理，C 组仍然有稠密和稀疏两路，只是把多路合并方式从「交错」换成了「RRF」。

历史版本与阶段 3 基线：

| 步骤 | 配置 | 说明 |
|---|---|---|
| v2.0 | PyMuPDF + recursive 切分，稠密单路 | 历史基线 |
| v2.1 | MinerU + best_practice 切分 + 图片描述，稠密单路 | 历史基线 |
| A | 同一 v2.1 索引，稠密单路，**CPU 查询嵌入 + ef=512** | 阶段 3 重新基线，非技术增益 |

### 为什么 A 要重新基线

历史 v2.1 使用 MPS 查询嵌入 + Milvus 默认 `ef`。同一批题在 MPS 上两次运行会出现 1 道题翻转（约 1.5 pp）；回填稀疏向量又触发了 Milvus 段重写，稠密单路的近似检索结果随之轻微变化。为了得到可绘图的稳定趋势，阶段 3 统一改为：

- **查询嵌入固定 CPU**：CPU 前向可复现，67 条查询多花约 50 ms/条；
- **稠密检索 `ef=512`**：2592 条切片的集合上基本等价于精确检索，减少 ANN 近似误差。

因此从 v2.1 的 50.75% 到 A 的 55.97% **不是阶段 3 的技术增益**，而是评测环境修正。阶段 3 的增量必须看 **A → B → C → D → E/F**。

## 2. 总趋势

> 下表的机读版本见 `data/eval/reports/phase3/trend.csv`，可直接用于绘制折线图。

| 步骤 | Recall@1 | Recall@3 | Recall@5 | MRR@10 | HitRate@5 | 延迟 mean | 延迟 p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2.0 历史 | 17.16% | 32.59% | 42.79% | 0.3366 | 50.75% | 42.3 ms | 53.3 ms |
| v2.1 历史 | 17.91% | 45.02% | 50.75% | 0.3871 | 58.21% | 41.6 ms | 46.5 ms |
| **A 稠密基线** | 21.64% | 48.76% | 55.97% | 0.4379 | 64.18% | 91.7 ms | 109.5 ms |
| **B = A + 稀疏召回** | 21.64% | 48.01% | **60.70%** | **0.4467** | **68.66%** | 177.4 ms | 212.4 ms |
| **C = B + RRF 融合** | 18.66% | 49.75% | 59.95% | 0.4283 | 67.16% | 176.8 ms | 210.3 ms |
| **D = C + 精排** | **34.08%** | 55.22% | **67.91%** | **0.5565** | **76.12%** | 2354.6 ms | 2815.7 ms |
| **E = D + 查询改写** | **34.08%** | 54.73% | 66.42% | 0.5472 | 74.63% | 3354.8 ms | 3965.0 ms |
| **F = D + HyDE** | 28.86% | **56.72%** | 66.42% | 0.5117 | 73.13% | 6835.9 ms | 12686.5 ms |

### 每一步的增量（B/C/D 相邻比较；E/F 以 D 为对照）

| 变化 | ΔRecall@5 | ΔMRR | ΔHitRate@5 | Δ延迟 mean | 结论 |
|---|---:|---:|---:|---:|---|
| A → B：加稀疏召回 | **+4.73 pp** | +0.0088 | +4.48 pp | +85.7 ms | 便宜且有效，默认开启 |
| B → C：换 RRF 融合 | -0.75 pp | -0.0184 | -1.49 pp | -0.6 ms | 不是免费午餐，见 3.2 |
| C → D：加精排 | **+7.96 pp** | **+0.1282** | **+8.96 pp** | +2177.8 ms | 单项增益最大，延迟是代价 |
| D → E：加查询改写 | -1.49 pp | -0.0093 | -1.49 pp | +1000.2 ms | 当前语料不划算，默认关闭 |
| D → F：加 HyDE | -1.49 pp | -0.0448 | -2.99 pp | +4481.3 ms | 按查询类型条件使用 |

> E 与 F 是**平行对照**：两者都是「D + 一项技术」。自动生成的 `matrix_summary.md` 也按「B vs A、C vs B、D vs C、E vs D、F vs D」计算 Δ，不会把 F 和 E 相减。

### 为什么 E/F 不做成「D + 改写 + HyDE」的继续叠加

因为这样会破坏**单一变量归因**：

- 如果 F = E + HyDE，那么 F 与 E 的差值确实能归因到 HyDE；但 **F 与 D 的差值就同时包含「改写」和「HyDE」两项**，无法回答「HyDE 单独值不值」。
- 查询改写和 HyDE 都发生在召回之前，改的是同一段查询文本，它们不是流水线上前后依赖的两道工序，而是**两种可选的查询理解方案**。改写的输出会成为 HyDE 的输入，两者叠加时存在交互效应（改写补的型号可能被 HyDE 改写成通用话术）。
- 所以 A~F 的设计是：**D 作为共同对照，E 测改写的独立增量，F 测 HyDE 的独立增量**。这也和 `PLAN.md` §5.5 的「E / F 平行对照」一致。

如果产品上确实想看「两个都开」的效果，应另做一个 **2×2 因子实验**：

| 组 | 查询改写 | HyDE |
|---|---|---|
| D | 关 | 关 |
| E | 开 | 关 |
| F | 关 | 开 |
| G（新增） | 开 | 开 |

这样才能同时估计两个主效应和它们的交互效应。G 组是另一个实验问题，不属于 A~F 的单一变量矩阵。

## 3. 分维度趋势

| 维度 | 题数 | A R@5 / MRR | B R@5 / MRR | C R@5 / MRR | D R@5 / MRR | E R@5 / MRR | F R@5 / MRR |
|---|---:|---|---|---|---|---|---|
| `single_hop` | 32 | 56.25% / 0.3212 | 65.62% / 0.3315 | 65.62% / 0.3477 | 78.12% / 0.4740 | 75.00% / 0.4674 | **84.38% / 0.5315** |
| `multi_hop` | 16 | 50.00% / 0.5938 | 47.92% / 0.5839 | 44.79% / 0.4995 | 46.88% / **0.6011** | 46.88% / 0.5750 | **50.00%** / 0.6000 |
| `exact_code` | 12 | 62.50% / 0.5813 | 66.67% / 0.6022 | **75.00%** / 0.5861 | 75.00% / **0.6948** | 75.00% / 0.6948 | 45.83% / 0.3480 |
| `table_figure` | 7 | 57.14% / 0.3690 | 57.14% / 0.3929 | 42.86% / 0.3635 | 57.14% / **0.5952** | 57.14% / 0.5952 | 57.14% / 0.5000 |

几个一眼可见的事实：

- **精排把 `single_hop` 和 `table_figure` 拉了起来**：`table_figure` 从 C 的 42.86% 回到 57.14%，MRR 从 0.3635 到 0.5952。
- **HyDE 的收益与代价极端分化**：`single_hop` 84.38%（最高），但 `exact_code` 45.83%（最低），MRR 从 0.6948 掉到 0.3480。
- **`multi_hop` 始终是短板**：即使 D 组也只有 46.88%。这类题需要跨片段、跨文档推理，单轮向量召回 + 精排触及天花板，留给阶段 5 图谱召回。

## 4. 每一步的结论

### 4.1 稀疏召回（B）：便宜且有效的第一增强

- Recall@5 +4.73 pp，HitRate +4.48 pp，延迟只增加 86 ms。
- 收益主要集中在 `single_hop`（+9.37 pp）与 `exact_code`（+4.17 pp）。
- `multi_hop` 小幅退化（-2.08 pp）是「关闭融合时按名次交错」的代价，不是稀疏召回本身。
- 详细报告：[3.1 稀疏召回](./phase-3-sparse-recall.md)

### 4.2 RRF 融合（C）：没有跑赢简单交错

- 默认 RRF（k=60，等权）比 B 低 0.75 pp Recall@5、0.0184 MRR。
- 它让 `exact_code` 从 66.67% 升到 75.00%，却让 `table_figure` 从 57.14% 掉到 42.86%、`multi_hop` MRR 掉 0.0844。
- 把 `k` 调到 10 后，完整 67 题 Recall@5 回到 60.45%，仍低于交错的 60.70%，MRR 也低 0.0141。
- **开精排后，RRF 与交错完全等价**：`D_rerank` 与 `D_alt_interleave_rerank` 指标逐项相同，因为精排会重排全部 50 条候选。
- 结论：保留实现与开关，但不要宣称 RRF 必然优于简单拼接；轻量无精排模式优先交错拼接。
- 详细报告：[3.2 RRF 融合](./phase-3-reciprocal-rank-fusion.md)

### 4.3 精排（D）：单项增益最大，延迟也最大

- Recall@5 +7.96 pp，MRR +0.1282，HitRate +8.96 pp，Recall@1 从 18.66% 到 34.08%。
- 平均延迟从 177 ms 涨到 2355 ms（约 13 倍），p95 2.82 s。
- 所有维度 MRR 都提升；`exact_code` Recall@5 不变但 MRR 0.5861 → 0.6948，说明它把正确结果从「第 3~5 名」提到「第 1~2 名」。
- 精排失败会降级为融合顺序，不会拖垮问答链路。
- 详细报告：[3.3 BGE 精排](./phase-3-rerank.md)

### 4.4 查询改写（E）：当前语料没有收益

- Recall@5 -1.49 pp，MRR -0.0093，HitRate -1.49 pp；延迟 +1.0 s。
- `exact_code` 与 `table_figure` 完全不变，`single_hop` -3.12 pp。
- 改写把「G540 怎么加内存」扩成「G540 笔记本如何加装或升级内存」，也补了「含义及原因」「方法及注意事项」这类泛化词，可能把具体操作步骤挤下去。
- 结论：默认关闭，保留开关用于后续语料/模型对比。
- 详细报告：[3.4 查询改写](./phase-3-query-rewrite.md)

### 4.5 HyDE（F）：单跳神器，型号杀手

- 整体 Recall@5 -1.49 pp、MRR -0.0448、HitRate -2.99 pp；延迟 +4.48 s，p95 12.69 s。
- `single_hop` Recall@5 84.38%（+6.26 pp）、MRR 0.5315（+0.0575）；但 `exact_code` Recall@5 75.00% → 45.83%，MRR 0.6948 → 0.3480。
- 原因：Prompt 禁止编造型号/故障码，HyDE 只能生成通用排障话术，UT196 / Err 06 这类精确词项丢失。
- 早期温度 0.1 的两次运行曾出现 68.66% / 70.90% 的 Recall@5，固定温度 0 后回落到 66.42%。**HyDE 对生成文本高度敏感，评测必须固定温度、不能挑运行**。
- 结论：默认关闭；若未来做查询类型路由，只对描述性 `single_hop` 条件开启，绝不对 `exact_code` / `table_figure` 开启。
- 详细报告：[3.5 HyDE](./phase-3-hypothetical-document.md)

## 5. 推荐配置

| 场景 | 配置 | Recall@5 | MRR | 延迟 mean | 说明 |
|---|---|---:|---:|---:|---|
| **质量默认** | D：混合召回 + RRF + 精排 | **67.91%** | **0.5565** | 2.35 s | 综合指标最好，推荐作为默认 |
| 低延迟 | B：混合召回 + 交错，无精排 | 60.70% | 0.4467 | 177 ms | 延迟敏感场景 |
| 单跳描述题质量 | F 条件开启 HyDE | — | — | 6.84 s | 仅 `single_hop`；禁止用于型号/表格题 |
| 不推荐默认 | E 查询改写 | 66.42% | 0.5472 | 3.35 s | 当前语料无收益 |

**关于开关默认值**：`.env.example` 已按推荐配置写成 `ENABLE_RERANK=true`、`ENABLE_DENSE_RECALL=true`、`ENABLE_SPARSE_RECALL=true`、`ENABLE_QUERY_REWRITE=false`、`ENABLE_HYPOTHETICAL_DOCUMENT=false`；图谱与自修正分别在阶段 5/6 再开。`ENABLE_FUSION` 在开精排时对最终结果无影响，可按实验需要保留。

## 6. 复现

```bash
# 1) 首次为旧索引回填稀疏向量（只做一次）
uv run python scripts/backfill_sparse_vectors.py

# 2) 跑完整 A~F 矩阵（CPU 查询嵌入保证可复现，MPS 精排保证速度）
EMBEDDING_DEVICE=cpu RERANK_DEVICE=mps \
uv run python scripts/eval_retrieval.py --matrix \
  --ids-file data/eval/annotation/v2_scored_ids.txt \
  --top-k 20 \
  --output-dir data/eval/reports/phase3

# 3) 生成绘图数据
uv run python scripts/build_trend_report.py
```

## 7. 交付物

### 报告

- [3.1 稀疏召回](./phase-3-sparse-recall.md)
- [3.2 RRF 融合](./phase-3-reciprocal-rank-fusion.md)
- [3.3 BGE 精排](./phase-3-rerank.md)
- [3.4 查询改写](./phase-3-query-rewrite.md)
- [3.5 HyDE](./phase-3-hypothetical-document.md)

### 原始数据与绘图

- [matrix_summary.md](computer:///Users/longyang/development/python-workspace/rag/data/eval/reports/phase3/matrix_summary.md) —— A~F 汇总表（脚本生成）
- [matrix_summary.json](computer:///Users/longyang/development/python-workspace/rag/data/eval/reports/phase3/matrix_summary.json) —— 机读汇总
- [trend.csv](computer:///Users/longyang/development/python-workspace/rag/data/eval/reports/phase3/trend.csv) —— **趋势图直接用的宽表**
- [trend.json](computer:///Users/longyang/development/python-workspace/rag/data/eval/reports/phase3/trend.json) —— 含完整配置快照
- 每组原始报告：`A_dense_baseline.json`、`B_sparse.json`、`C_rrf.json`、`D_rerank.json`、`E_query_rewrite.json`、`F_hyde.json`
- 诊断报告：`D_alt_interleave_rerank.json`、`C_rrf_k10_w1.0.json`、`C_rrf_k10_w2.0.json`

### 代码

- [sparse.py](file:///Users/longyang/development/python-workspace/rag/src/shopkeeper_brain/retrieval/sparse.py)
- [reciprocal_rank_fusion.py](file:///Users/longyang/development/python-workspace/rag/src/shopkeeper_brain/retrieval/fusion/reciprocal_rank_fusion.py)
- [bge_reranker.py](file:///Users/longyang/development/python-workspace/rag/src/shopkeeper_brain/rerank/bge_reranker.py)
- [llm_rewriter.py](file:///Users/longyang/development/python-workspace/rag/src/shopkeeper_brain/query/llm_rewriter.py)
- [hypothetical_document.py](file:///Users/longyang/development/python-workspace/rag/src/shopkeeper_brain/query/hypothetical_document.py)
- [backfill_sparse_vectors.py](file:///Users/longyang/development/python-workspace/rag/scripts/backfill_sparse_vectors.py)
- [build_trend_report.py](file:///Users/longyang/development/python-workspace/rag/scripts/build_trend_report.py)
- [eval_retrieval.py](file:///Users/longyang/development/python-workspace/rag/scripts/eval_retrieval.py) —— 新增 `--matrix`
- [eval_generation.py](file:///Users/longyang/development/python-workspace/rag/scripts/eval_generation.py) —— 同步注册稀疏/融合/精排/改写/HyDE；开精排时上下文降为 5 条
- 单测：`test_sparse_retriever.py`、`test_retrieval_fusion.py`、`test_rerank.py`、`test_query_understanding.py`、`test_pipeline_stage3.py`

## 8. 限制与下一步

### 限制

- v2.0 / v2.1 是历史环境（MPS + 默认 ef）；A 是重新基线。跨这条线看趋势会被环境修正干扰，阶段 3 的结论只看 A 之后。
- E / F 各只跑了一次；虽然温度固定为 0，LLM 服务端不保证逐字一致。
- 精排是延迟主因；当前没有做候选裁剪、批处理或缓存。
- `multi_hop` 与 `table_figure` 仍然是弱项：D 组 `multi_hop` Recall@5 46.88%，`table_figure` 57.14%。
- 本阶段只评检索指标，不评生成答案质量；生成评测在独立脚本与报告中。

### 下一步

1. **阶段 4**：API / 前端联调，把 D 配置作为默认问答链路。
2. **阶段 5**：接入图谱召回，重点攻 `multi_hop`；三路召回需要重新做 RRF 权重与消融。
3. **阶段 6**：自修正回环；届时再评估是否需要按查询类型路由 HyDE。
4. 若要进一步压延迟：精排候选从 50 降到 20~30、对精排分数做缓存、或按查询类型决定是否精排。

## 9. PLAN 验收对照

| PLAN 验收项 | 实际结果 | 结论 |
|---|---|---|
| A~F 六组全部跑通，输出对比表 | 6 组 + 3 组诊断，67 题计分 | ✅ |
| B 优于 A（稀疏召回有效） | Recall@5 55.97% → 60.70%（+4.73 pp） | ✅ |
| B 的 `exact_code` 提升最明显 | `exact_code` +4.17 pp；最大提升是 `single_hop` +9.37 pp | ⚠️ 提升成立，但「最明显」的原预期不成立 |
| D 优于 C（精排有效） | Recall@5 59.95% → 67.91%（+7.96 pp） | ✅ |
| 精排延迟增量可接受 | 177 ms → 2355 ms（约 13 倍） | ⚠️ 质量优先可接受，低延迟场景应回退 B |
| E 与 F 的结论明确 | E 66.42%、F 66.42%，都低于 D 67.91% | ✅ 改写无收益；HyDE 单跳有效但伤害型号题，默认都关 |
| 任一开关关闭后正常运行 | 单测覆盖 `NoopReranker`、单路召回、空融合等降级路径 | ✅ |
| RRF 某一路为空时正常降级 | `test_retrieval_fusion.py` 覆盖 | ✅ |
| 每组只比上一组多一项技术 | B/C/D 依次递增；E/F 都以 D 为平行对照 | ✅ |
| 每份报告含 `ablation_config` 快照 | 六组 JSON 均含快照与 `config_fingerprint` | ✅ |
| 单测覆盖 RRF / 权重 / 降级路径 | 173 项测试全绿 | ✅ |

**最重要的偏差**：PLAN 原以为稀疏召回主要救 `exact_code`，实测最大收益在
`single_hop`，`exact_code` 只提升 4.17 pp。原因是指标基线从 MPS 换到
CPU + ef=512 后，A 组的 `exact_code` 已经是 62.50%，而不是 v2.1 报告里的
33.33% —— 旧数字里有相当一部分是评测环境抖动，不是真实技术退化。这条偏差
必须写进报告，否则会把「环境修正」误记成「稀疏召回的功劳」。