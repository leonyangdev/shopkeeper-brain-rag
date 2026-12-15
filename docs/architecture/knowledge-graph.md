# 知识图谱架构

这个页面讲图谱能力**为什么这样设计**：schema 怎么定、抽取如何稳定、写图副作用放在哪、开关如何不侵入算法。检索流程与验收数据见[阶段 5](/phases/phase-5)。

## 多跳题的证据排序

想定位「图路已经召回，精排后却找不到」的问题，建议先读[一段图谱证据怎样进入前五](/architecture/graph-ranking)，再用[开发集消融与全量报告](/phases/phase-5-graph-ranking)核对变化。

阶段 5 的精排逐块比较整道题和原文。多跳题的一个证据块经常只回答其中一部分，因此即使进入精排候选，也可能落在最终前五之后。这里采用两层判断。先保留正常语义排序，再逐跳判断候选能支持哪一步。最终的上下文预算仍用 `RERANK_TOP_K`，因此可以公平比较改动前后的完整证据命中率。

| 能力 | 消融短名 | 当前实现 |
| --- | --- | --- |
| 适用手册限定 | `product_scope` | 由用户原问题和手册目录确定检索范围，同步限制向量、路径及原文回查。 |
| 精排补语境 | `contextual_reranking` | 临时副本带上型号、叶子标题与本段有出处的图实体，恢复原文后再引用。 |
| 图谱证据覆盖 | `graph_coverage` | 先保留各需求的证据，再在剩余预算内寻找同手册、同主题的互补段落。 |
| 跳数感知精排 | `hop_aware_reranking` | 只对识别出多个证据需求的手册问题启用。本地 BGE 在同一批候选里按题意分别评分，优先为每一步选有相关主题和型号的证据。 |
| 图感知分数融合 | `graph_score_fusion` | 在语义排序后加入有原文出处的图信号。用名次百分位统一语义尺度，图分权重限制在配置范围内。 |
| 动态 Top K | `dynamic_top_k` | 随识别到的证据需求扩大图路、融合和精排候选数。生成上下文预算仍用 `RERANK_TOP_K`。 |
| 迭代检索 | `iterative_retrieval` | 如果第一次选出的原文仍缺一跳，从已确认路径找具体桥接实体，用该子问题做一轮有界补查。结果去重后重新排序。 |
| 证据链补全 | `evidence_completion` | 按路径回查遗漏的边证据，补回同章节相邻表头。打分可以合读两块，返回时仍分别引用原始切片。 |

`GRAPH_RETRIEVAL_STRATEGY=provenance` 在 Neo4j 截断路径前先比较题意和具体实体，再按同文档的引文或切片 ID 回查。`GRAPH_RETRIEVAL_STRATEGY=confidence` 保留阶段 5 的置信度策略，便于复现实验。`GRAPH_EXTRACT_STRATEGY=rules` 是新索引的默认设置，使用本地规则读取设备手册，显式选择 `llm` 才执行模型抽取。旧图已有的 `doc_id` 和引文可直接用于新版检索。

思路来自三类研究。Asai 等人的路径检索把分散段落视为推理链，HippoRAG 2 把原文段落融入图检索。Adaptive-RAG 按问题复杂度分配检索成本，IRCoT 用前一步证据指导接下来的检索。本项目保留现有 Neo4j 和 BGE，通过轻量规则完成查询规划。 [推理路径检索](https://iclr.cc/virtual_2020/poster_SJgVHkrYDH.html) · [HippoRAG 2](https://proceedings.mlr.press/v267/gutierrez25a.html) · [Adaptive-RAG](https://aclanthology.org/2024.naacl-long.389/) · [IRCoT](https://aclanthology.org/2023.acl-long.557/)

在 Neo4j 已启用时，可以用以下命令运行推荐组合 K。比较单项时，固定 `GRAPH_RETRIEVAL_STRATEGY=provenance`、索引、题目与上下文预算，每次只新增一个开关。报告保存完整开关与 `config_fingerprint`，并记录每道多跳题的图路名次、融合名次、精排候选、最终上下文、补查次数及完整证据命中率。当前的完整证据指标使用现有黄金切片标注，答案正确率需单独评测。 [HotpotQA 支持事实评测](https://aclanthology.org/D18-1259/)

```bash
uv run python scripts/eval_retrieval.py --split dev \
  --enable dense sparse fusion rerank graph hop_aware_reranking evidence_completion \
    product_scope contextual_reranking graph_coverage \
  --disable query_rewrite hypothetical_document self_correction \
    graph_score_fusion dynamic_top_k iterative_retrieval \
  --output /tmp/graph-evidence-dev.json
```

CLI 用短名，API 的 `ablation` 字段用 `enable_` 前缀，环境变量用大写。没有识别出多个子问题时会跳过按跳精排。若题面明示多个带出处的图实体，图谱证据覆盖仍可单独工作。

### 历史对照（阶段 5.1）

现有索引 4 道 dev 多跳题上，固定五段上下文，基线 Recall@5 为 70.83%。只开按跳精排后为 83.33%，再开证据补全为 91.67%。完整证据命中从 2/4 提升到 3/4。顺序加入其余三项时，这批题的前五命中数维持原值。这些数字来自当时的调试记录。

80 题完整集的结果更保守：当前图谱基线 H 的整体 Recall@5 为 69.12%、多跳 46.88%；只多开按跳精排与证据补全后，整体 70.34%、多跳 52.08%，多跳证据完整率从 25.00% 提到 31.25%，`single_hop` 保持 78.12% 不变。H 与旧 G 的差异包含图谱策略从 `confidence` 切到 `provenance`，因此不能把 G→H 当作技术增益；详见[阶段 5.1](/phases/phase-5-evidence)。

## 1. 组件与依赖方向

```
knowledge_graph/
├── base.py                  BaseEntityExtractor 契约
├── schema.py                实体/关系定义 + 端点约束 + 版本号
├── model_tokens.py          型号识别（文件名 + 首屏正文）
├── llm_extractor.py         LLM 抽取实现
├── persisting_extractor.py  抽取 + 写图的包装
├── entity_linker.py         查询 → 实体
├── augmenter.py             关系链附加（默认空对象）
├── null_extractor.py        空对象
└── factory.py               按配置装配
```

依赖方向严格遵守分层铁律：

- `knowledge_graph/` 不认识 `pipeline/`，也不知道自己是否被启用
- `retrieval/graph.py` 依赖 `BaseGraphStore`、`BaseVectorStore` 和 `BaseEntityLinker` 契约
- `pipeline/factory.py` 通过能力层工厂把实体链接器与三路检索器接起来，脚本和 API 复用同一装配入口

## 2. 写路径：抽取在哪一步

```
解析 → 切片 → 图片增强 → 实体抽取 → 嵌入 → 写 Milvus
                              └→ 写 Neo4j
```

抽取被放在嵌入之前，原因是嵌入很贵、抽取失败率高：先抽完并确定 `entity_ids`，再一次性嵌入，避免「嵌入了但实体没抽出来」的半成品切片。

写图副作用封装在 `PersistingEntityExtractor`：

```python
class PersistingEntityExtractor(BaseEntityExtractor):
    def __init__(self, inner, graph_store): ...

    def extract(self, chunks):
        result = self.inner.extract(chunks)
        self.graph_store.upsert_entities(result.entities)   # 副作用
        self.graph_store.upsert_relations(result.relations)
        return result
```

索引流水线只拿到 `BaseEntityExtractor`，不需要 `if neo4j_enabled`。这就是「空对象 + 装饰器」组合的价值：差异收敛在工厂一处。

## 3. Schema 的取舍

### 3.1 封闭 vs 开放

封闭 schema 要求 LLM 只能从给定类型里选。它牺牲了覆盖面，换来了三件事：

1. **可校验**：每条关系的端点类型可以逐条核对，非法关系在 Pydantic 阶段丢弃
2. **可消融**：实体类型是有限的，召回效果可以归因到具体类型
3. **可迁移**：类型集合是业务语言，换抽取模型不影响下游 Cypher

代价在第一轮就暴露了：故障诊断五类覆盖不了操作手册的「功能/量程/精度」，321 个窗口里 209 个抽不出东西。v2 增加 `Feature` 后，`Feature` 成为图谱最大的实体类型（1,613 个）。

**什么时候该扩 schema**：当某个维度的评测题持续召回失败，且失败原因是「内容抽不出来」而不是「抽出来没排上」时。扩之前先看窗口空结果率，这是最直接的信号。

### 3.2 版本号为什么必须升

缓存 key 包含 `SCHEMA_VERSION` 与 `_PROMPT_VERSION`。原因不是洁癖：如果旧缓存不失效，同一张图里会混进旧 schema 的实体，G 组指标就无法归因到「新 schema 带来了什么」。

`SCHEMA_VERSION` 变化时还必须重建 collection 之外的图数据，否则旧实体与旧关系会残留。

### 3.3 双向关系

`has_component` 与 `part_of` 各存一条边。Neo4j 的关系索引只对出边方向有效，只存一条会让反向多跳退化成扫描。存储成本可以忽略，查询退化不能接受。

## 4. 抽取稳定性

### 4.1 文档级型号锚点

型号是图谱里最强的连接键。锚点识别的优先级：

1. 文件名里的型号（`UT196_用户手册.pdf` → `UT196`）
2. 文件名没有时，扫正文首屏前 2000 字符
3. 都没有则留空，不猜

识别出的型号会写进每个窗口的提示词，并作为 `Product` 实体挂到整篇文档的所有切片。**锚点必须挂全篇**，否则「型号 → 部件」这类查询只能命中封面页。

### 4.2 输入清洗

进入提示词之前必须剥离 Markdown 图片 URL。图片地址里带 doc_id（UUID），型号正则会把 UUID 的片段识别成型号，实测污染了 28 个切片。

### 4.3 单条容错

模型偶尔输出端点类型不符的关系（例如把 Feature 标成 Component）。处理原则是**只丢违规的那一条**，保留同窗口的其余结果。整窗作废会让一次小错放大成整节内容缺失。

### 4.4 失败降级

- 单窗口重试耗尽后跳过，记录日志
- 某份文档图谱为空时，切片仍然有稠密与稀疏向量，检索不受影响
- Neo4j 不可用时，`get_graph_store` 返回空对象，检索退回双路

## 5. 读路径：实体链接与多跳

```
query
  → EntityLinker：精确名 / 别名 / 型号归一
  → Neo4jStore.find_paths(max_hops=2)
  → 路径末端 chunk_id 去重
  → RetrievedChunk(source=graph)
```

- **为什么链接要容错**：用户不会写出与图谱完全一致的实体名。型号统一大写、去掉空格与连字符后再匹配
- **为什么是 2 跳**：1 跳只能查到「型号有什么部件」，2 跳能到「部件的故障与方案」。3 跳在当前图谱密度下会引入大量噪声
- **为什么 score 用路径置信度**：图谱没有天然的相似度分数，路径累计置信度是唯一可用的排序信号；代价是同一锚点下的切片会并列（见阶段 5 的已知问题）

## 6. 开关与降级

| 开关 | 关闭后的行为 |
|---|---|
| `neo4j_enabled` | 工厂返回 `NullEntityExtractor` + `NullGraphStore`，索引不抽、不写图 |
| `enable_graph_recall` | 编排层不调用 `GraphRetriever`，等价双路召回 |

两个开关职责不同：前者决定「图存不存在」，后者决定「查不查图」。只开 `neo4j_enabled` 可以让图持续更新，但检索不依赖它，便于灰度。

## 7. 缓存

| 维度 | 是否进缓存 key | 原因 |
|---|---|---|
| 窗口文本 | 是 | 文本变了结果必须重算 |
| schema 版本 | 是 | 类型集合变了，语义不同 |
| 提示词版本 | 是 | 提示词改了输出会变 |
| 模型名 | 是 | 不同模型输出风格不同 |
| 温度 | 否（固定 0） | 抽取要求稳定复现，不允许随机 |

缓存目录 `data/graph_cache/` 被 gitignore。清空它等价于付一次全量抽取费用。

## 8. 已知边界

- 抽取质量受模型能力限制，小模型容易混淆 Feature 与 Component
- 孤立实体（有节点无边）会占用存储，但不会影响检索正确性
- 图谱不做增量合并：同一实体在不同文档里名称不完全一致时，会生成两个节点。当前靠型号归一缓解，没有做实体消歧

## 9. 相关文档

- [阶段 5 · 验收数据与结论](/phases/phase-5)
- [阶段 5.1 · 多跳证据排序](/phases/phase-5-evidence)
- [架构总览](/architecture/overview)
- [元数据设计](/architecture/metadata) —— `entity_ids` 字段的来源
