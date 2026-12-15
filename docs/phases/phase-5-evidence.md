# 阶段 5.1 · 多跳证据排序与证据链补全

阶段 5 解决了「图谱能不能召回候选」，但没有解决「候选能不能按题目要求进入固定 5 段上下文」。本阶段不扩大最终上下文预算，而是在同一个候选池里重新回答两个问题：

1. 这道题到底需要哪几段证据？
2. 每段证据里，哪些切片必须一起出现才算完整？

本页保留阶段 5.1 的基线。当前方案和可交互的证据去向见[阶段 5.2](/phases/phase-5-graph-ranking)。

## 1. 问题诊断

阶段 5 的图谱路召回很活跃，但多跳题仍然没有提升。诊断数据指向 Post-Retrieval：

| 环节 | 多跳表现 | 含义 |
|---|---:|---|
| 候选池覆盖 | 83.3% | 黄金切片大多已经召回 |
| 最终上下文覆盖 | 45.7% | 大量证据在融合、精排或上下文截断时掉出前五 |

根因不是「召回不到」，而是三件事：

- **整题打分偏弱**：BGE 拿整道多跳题和一个切片比较，切片只回答其中一步，分数自然不高。
- **路径终点不等于答案**：图谱召回的是路径末端切片，但黄金证据可能是该节点的故障处理或操作步骤。
- **证据被切片拆开**：表头和数据行、操作前提和操作步骤分属不同切片，单独一段读不出完整事实。

## 2. 设计

### 2.1 按跳精排：先保证每步都有证据

`core/evidence.py` 用领域规则把问题拆成可核验的证据需求，例如：

```text
CB304n 恢复出厂点哪个菜单，静态地址应该放在哪个子网
  → 恢复出厂菜单
  → 默认 IP 与子网掩码
```

`pipeline/evidence.py` 对每个需求分别让本地 BGE 给候选打分，优先为每一步选一条同时满足主题词和型号的证据，再用全局排序补齐剩余槽位。

设计取舍：

- **只在识别到多个明确需求时启用**：单跳题继续走原排序，避免为了多跳牺牲单跳。
- **规则而不是再调一次 LLM**：规则可复现、零额外费用，失败时自动退回原问题。
- **最终上下文仍是 `RERANK_TOP_K`**：不靠扩大 Top K 掩盖排序问题，前后指标才可比。

### 2.2 证据链补全：把拆开的证据合起来读

`pipeline/evidence.py` 的 `complete_context` 会让已选中的证据组在上下文中保持完整；`GraphRetriever` 会沿路径回查关系对应的原文切片，补回遗漏的边证据。

关键边界：

- **只补有原文出处的证据**：不把「实体相邻」当成「事实成立」。
- **打分文本和引用切片分开**：表头可以拼到表行上一起打分，但返回给生成器的仍是各自原始切片。
- **预算仍然固定**：补全不能突破 `RERANK_TOP_K`，否则只是换一种方式扩大上下文。

### 2.3 图感知融合、动态 Top K、迭代补查

这三项保留为独立开关，默认关闭：

| 能力 | 作用 | 默认 |
|---|---|---|
| 图感知分数融合 | 语义名次百分位 + 有出处的图分，权重上限 0.10 | 关 |
| 动态 Top K | 按识别到的证据需求扩大候选池，不扩大最终上下文 | 关 |
| 迭代补查 | 首轮缺跳时，用桥接实体做一轮有界补查 | 关 |

在当前 dev 与 80 题上，这三项没有带来额外的前五命中提升，迭代补查也没有触发。因此它们保留为实验能力，不作为默认组合。

## 3. 指标

### 3.1 dev 小样本（4 道多跳题）

| 指标 | 基线 | 优化后 |
|---|---:|---:|
| 多跳 Recall@5 | 70.83% | **91.67%** |
| 前 5 段找齐全部黄金证据 | 2/4 | **3/4** |
| dev 整体 Recall@5 | 81.37% | **86.27%** |
| `single_hop` Recall@5 | 87.50% | 87.50% |
| P95 检索延迟 | 约 2.6 s | 约 4.9 s |

典型变化：

- CB304n 的恢复出厂菜单从第 17 名进入第 1 名。
- UT71 的回读与发送说明从榜外进入第 3 名；拆开的表头与「9999 条」数据行一起进入前五。
- UT71 的另一条 USB 导出说明仍在第 5 名之外，说明补全不是万能的。

### 3.2 80 题完整集（68 题计分）

| 指标 | H 当前图谱基线 | I 多跳证据排序 | 变化 |
|---|---:|---:|---:|
| 整体 Recall@5 | 69.12% | **70.34%** | +1.22 pp |
| 多跳 Recall@5 | 46.88% | **52.08%** | +5.21 pp |
| 整体证据完整率@5 | 63.24% | **64.71%** | +1.47 pp |
| 多跳证据完整率@5 | 25.00% | **31.25%** | +6.25 pp |
| `single_hop` Recall@5 | 78.12% | 78.12% | 不变 |
| P95 检索延迟 | 2,955 ms | 3,323 ms | +368 ms |

这里必须区分两个基线：

- **旧 G** 使用阶段 5 的 `confidence` 图谱策略，80 题 Recall@5 为 69.85%。
- **H** 固定新版 `provenance` 图谱策略，但关闭五项证据开关，Recall@5 为 69.12%。
- **I** 在 H 上只多开按跳精排与证据链补全，才是本阶段的净效果。

因此 G → H 不是技术增益，H → I 才是。

### 3.3 为什么 80 题提升比 dev 小

dev 只有 4 道多跳题，其中 1 题从「证据不完整」变成「完整」，就会让多跳 Recall 波动 8 个百分点。80 题有 16 道多跳题，52.08% 更接近真实水平。

这也说明：**方向有效，但还没有到「多跳问题基本解决」的程度**。多跳证据完整率 31.25% 意味着仍有近七成多跳题没有在固定 5 段内凑齐全部黄金证据。

## 4. 开关与默认组合

本阶段新增五个开关，全部进入 `AblationConfig`、`.env`、问答 API 的 `ablation` 字段和 `scripts/query.py --enable`：

| 开关 | 默认 | 说明 |
|---|---|---|
| `enable_hop_aware_reranking` | 开 | 按识别出的证据需求分别精排 |
| `enable_evidence_completion` | 开 | 合并证据组、回查路径边证据 |
| `enable_graph_score_fusion` | 关 | 图分融合，仅给有出处的证据加分 |
| `enable_dynamic_top_k` | 关 | 按跳扩大候选池 |
| `enable_iterative_retrieval` | 关 | 首轮缺跳时有界补查 |

阶段 5.1 的默认组合为「Graph + 按跳精排 + 证据链补全」。关闭任意一项都必须有明确降级路径：

- 关闭按跳精排 → 回到整题精排。
- 关闭证据补全 → 不合并表头/数据行，也不回查路径边证据。
- 关闭图分融合 → 只用语义名次。
- 关闭动态 Top K → 使用固定候选预算。
- 关闭迭代补查 → 只跑首轮检索。

## 5. 指标报告页

前端 `/metrics` 页面直接读取后端 `GET /api/v1/metrics`，把 `data/eval/reports/` 下的报告聚合成时间轴：

- **H · 图谱原文出处基线**：80 题、`provenance` 策略、五项证据开关关闭。
- **I · + 多跳证据排序**：80 题、H + 按跳精排 + 证据链补全。
- **证据完整率@5 卡片**：同时展示整体与多跳的证据完整率。
- **配置快照**：展示「按跳精排」「证据链补全」等开关，避免把配置差异误读成算法差异。

报告文件：

| 报告 | 路径 |
|---|---|
| H 基线 | `data/eval/reports/phase5_evidence/H_provenance_baseline.json` |
| I 推荐组合 | `data/eval/reports/phase5_evidence/I_hop_completion.json` |
| I 完整五项组合 | `data/eval/reports/phase5_evidence/I_hop_evidence.json` |
| dev 复现 | `data/eval/reports/phase5_evidence/codex_rerun_optimized.json` |

## 6. 复现命令

```bash
# 开发集复现 H 基线（Graph + provenance，证据开关全关）
uv run python scripts/eval_retrieval.py --split dev \
  --enable dense sparse fusion rerank graph \
  --disable query_rewrite hypothetical_document self_correction \
    product_scope contextual_reranking graph_coverage \
    hop_aware_reranking graph_score_fusion dynamic_top_k \
    iterative_retrieval evidence_completion \
  --output /tmp/H_provenance_dev.json

# 开发集复现 I 推荐组合（H + 按跳精排 + 证据链补全）
uv run python scripts/eval_retrieval.py --split dev \
  --enable dense sparse fusion rerank graph \
    hop_aware_reranking evidence_completion \
  --disable query_rewrite hypothetical_document self_correction \
    product_scope contextual_reranking graph_coverage \
    graph_score_fusion dynamic_top_k iterative_retrieval \
  --output /tmp/I_hop_dev.json
```

比较单项时固定索引、题目、`GRAPH_RETRIEVAL_STRATEGY=provenance` 和上下文预算，每次只新增一个开关。

## 7. 已知边界

- **只验证检索证据，不验证最终答案正确率**。证据进入前五不等于模型一定答对。
- **多跳证据完整率仍然偏低**。80 题只有 31.25%，还有大量题没有凑齐全部黄金切片。
- **延迟上升**。按跳精排会让 BGE 多打分，80 题 P95 增加约 368 ms。
- **规则识别有边界**。没有识别出多个明确需求时，按跳精排不会启用。
- **测试集已被用于本次 80 题报告**。配置冻结后的独立保留集仍需单独验收。
- **规则图谱“零 LLM 复现”尚未独立重建验证**。本次报告验证的是现有索引 + 新版排序。

## 8. 相关文档

- [阶段 5 · Graph RAG](/phases/phase-5) —— 图谱抽取、存储与阶段 5 基线
- [知识图谱架构](/architecture/knowledge-graph) —— schema、路径策略与证据排序设计
- [阶段 4 · API 与前端](/phases/phase-4) —— `/metrics` 页面与检索调试页
- [评测体系](/phases/phase-3) —— Recall、MRR、HitRate 与消融矩阵