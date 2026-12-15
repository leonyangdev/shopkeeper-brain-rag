# 架构总览

## 分层

```
接入层  api/            FastAPI 路由、Schema、依赖注入
编排层  pipeline/       IndexingPipeline · RAGPipeline
        orchestration/   可选的自修正状态图
能力层  parsing · chunking · image_processing · embedding · storage · retrieval
        rerank · query · generation · knowledge_graph
领域层  core/           Document · Chunk · RetrievedChunk · Answer
基础层  config/ · utils/
```

**依赖只允许向下**。能力层之间不得互相 import —— 例如 `retrieval` 不能
直接 import `embedding` 的具体实现，只能由 `pipeline` 把 embedder 注入进去。
这条约束让每个能力层都可以独立单测，也让替换实现不影响邻居。

> 阶段 0 落地 `core/`、`config/`、`utils/` 与空对象实现；阶段 1 落地
> `parsing/`、`chunking/`、`embedding/`、`storage/`（Milvus）与
> `pipeline/indexing.py`；阶段 2 落地 `retrieval/`（稠密）、`generation/`、
> `knowledge_graph/augmenter.py`、`pipeline/rag.py` 与 `evaluation/`；
> 阶段 2.1 把解析切到 MinerU、切片切到 `best_practice`，并新增
> `image_processing/` 与图片增强。
>
> 阶段 3 已落地 `retrieval/sparse.py`、`retrieval/fusion/`、`rerank/` 与
> `query/`，读路径补齐为「可选改写 → 稠密+稀疏召回 → RRF → 精排」；阶段 4
> 落地 `api/` 与 `frontend/`；阶段 5 落地 `knowledge_graph/` 全链路、
> `storage/neo4j_store.py` 与 `retrieval/graph.py`，读路径扩展为三路召回。
> 阶段 5.2 补上[图谱证据选择](/architecture/graph-ranking)。阶段 6 的自修正与直线流程复用召回和排序，阶段 7 评估生成质量。索引链路细节见[Indexing Pipeline](/architecture/indexing)，
> v2.1 的取舍见[阶段 2.1](/phases/phase-2.1)，阶段 3 的实测见
> [阶段 3](/phases/phase-3)，图谱设计见[知识图谱架构](/architecture/knowledge-graph)。

## 两条流水线

### Indexing Pipeline（写路径）

```
PDF → 解析 → 图片增强 → 切片 → 向量化（稠密 + 稀疏） → 入库
                                  └→ 实体抽取 → 图谱（阶段 5，已实现）
```

v2.1 的默认解析是 MinerU，默认切片是 `best_practice`。图片由 MinerU 抽出后，
Qwen2.5-VL 生成标题与描述，上传 MinIO，再把 URL 与描述写回 Markdown；图片
不单独成 chunk，而是随正文切片进入索引，前端按 URL 展示原图。

### Retrieval & Generation Pipeline（读路径）

```
用户原问题 → 解析适用手册范围，保留原问题并可选改写或 HyDE
  ↓
稠密、稀疏、图谱三路召回 → 融合 → 补齐原文
  ↓
整题精排 → 按跳选择 → 图谱证据覆盖 → 选取上下文
  ↓
生成带原文引用的答案
```

图谱使用原文出处策略时，路径随候选进入排序。可选的 [LangGraph 自修正](/phases/phase-6)会在质量不足时重试，再走同一套召回与排序。更详细的路径与边界见[图谱证据怎样进入前五](/architecture/graph-ranking)。

## 为什么一个模型出两路向量

BGE-M3 一次前向同时输出稠密（1024 维）与稀疏（250002 维词表上的 lexical
weight）。稠密负责语义相近（「机器不转了」匹配「设备无法启动」），稀疏负责
精确命中（型号、故障码、规格数值）。两者量纲完全不同，因此融合用只看排名
的 RRF，而不是直接加权求和。

## 读路径的组成

| 步骤 | 做什么 | 关闭后的降级 |
|---|---|---|
| 查询理解 | 可选 LLM 改写（型号消歧）或 HyDE（生成假设段落） | 直接用原问题 |
| 手册范围 | 用户原问题匹配适用型号，各路共享可见手册并集 | 保留当前租户可见范围 |
| 多路召回 | 稠密 + 稀疏并行，各路取 top-k | 只留有命中的路 |
| 图谱召回 | 实体链接 → 同文档路径 → 核对出处 → 原文切片 | 退回两路 |
| 融合 | RRF 打分合并，同 chunk 分数相加 | 按各路名次交错拼接 |
| 精排 | 给临时副本补充型号、小节与有出处的实体，再用 BGE 逐对打分 | 不执行语义重排 |
| 证据选择 | 多跳时先保留各子问题证据，再从图实体找互补原文 | 沿用已有排名 |
| 生成 | 取精排 top-5 作为上下文，答案带页码引用 | 同左 |

**整题精排使用原始问题**，按跳精排使用从原问题拆出的证据需求。改写与 HyDE 仅改变召回用的检索式。开关全部在 `pipeline/rag.py` 生效，能力层不知道自己在消融矩阵的
哪一组。

阶段 3 的实测结论：稀疏召回最便宜（+4.73 pp Recall@5，+86 ms）；RRF 默认
没有跑赢简单交错；精排增益最大（+7.96 pp）但延迟约 13 倍；查询改写当前语料
无收益；HyDE 对单跳有效却严重伤害型号题。当时推荐 D（混合召回 + RRF + 精排），
详见[阶段 3](/phases/phase-3)。

启用图谱时可使用[组合 K](/phases/phase-5-graph-ranking)。在默认的 5 段预算下，评测分别记录整题原始名次、最终名次与实际上下文。

## 预留的设计

知识图谱不是「以后再加」，而是从阶段 1 就把接口、字段与配置准备好：

| 预留项 | 形态 |
|---|---|
| 图谱存储 | `BaseGraphStore` 接口 + `NullGraphStore` 空实现 |
| 实体抽取 | `BaseEntityExtractor` 接口 + `NullEntityExtractor` 空实现 |
| 切片字段 | `entity_ids`、`parent_chunk_id`、`chunk_level` 建表即存在 |
| 召回结果 | `RetrievedChunk.graph_paths` 默认 None |
| 召回来源 | `RecallSource.GRAPH` 已定义 |
| 配置 | `NEO4J_ENABLED` 和 `ENABLE_GRAPH_RECALL` 默认关闭。型号限定与精排语境可单独使用 |

用空对象而不是 `if settings.neo4j_enabled`，是因为条件判断会散落在每个
调用点，且几乎不会被测试覆盖；空对象把差异收敛在工厂一处。

阶段 5 已按这份预留接入：`pipeline/` 只多了一个抽取器注入点，`api/` 与
`core/` 没有为图谱新增分支。具体实现见[知识图谱架构](/architecture/knowledge-graph)。