# 架构总览

## 分层

```
接入层  api/            FastAPI 路由、Schema、依赖注入
编排层  pipeline/       IndexingPipeline · RAGPipeline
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
> `knowledge_graph/augmenter.py`、`pipeline/rag.py` 与 `evaluation/`。
> 阶段 2.1 把解析切到 MinerU、切片切到 `best_practice`，并新增
> `image_processing/` 与图片增强；融合、精排、查询理解随阶段 3~6 补齐。
> 索引链路细节见 [Indexing Pipeline](/architecture/indexing)，v2.1 的取舍见
> [阶段 2.1](/phases/phase-2.1)。

## 两条流水线

### Indexing Pipeline（写路径）

```
PDF → 解析 → 图片增强 → 切片 → 向量化（稠密 + 稀疏） → 入库
                                  └→ 实体抽取 → 图谱（阶段 5）
```

v2.1 的默认解析是 MinerU，默认切片是 `best_practice`。图片由 MinerU 抽出后，
Qwen2.5-VL 生成标题与描述，上传 MinIO，再把 URL 与描述写回 Markdown；图片
不单独成 chunk，而是随正文切片进入索引，前端按 URL 展示原图。

### Retrieval & Generation Pipeline（读路径）

```
提问 → 查询改写 → 多路召回 → 融合 → 精排 → 生成 → 答案 + 引用
                            └→ 图谱增强（阶段 5）
                            └→ 自修正回环（阶段 6）
```

## 为什么一个模型出两路向量

BGE-M3 一次前向同时输出稠密（1024 维）与稀疏（250002 维词表上的 lexical
weight）。稠密负责语义相近（「机器不转了」匹配「设备无法启动」），稀疏负责
精确命中（型号、故障码、规格数值）。两者量纲完全不同，因此融合必须用只看
排名的 RRF，而不是加权求和。

## 预留的设计

知识图谱不是「以后再加」，而是从阶段 1 就把接口、字段与配置准备好：

| 预留项 | 形态 |
|---|---|
| 图谱存储 | `BaseGraphStore` 接口 + `NullGraphStore` 空实现 |
| 实体抽取 | `BaseEntityExtractor` 接口 + `NullEntityExtractor` 空实现 |
| 切片字段 | `entity_ids`、`parent_chunk_id`、`chunk_level` 建表即存在 |
| 召回结果 | `RetrievedChunk.graph_paths` 默认 None |
| 召回来源 | `RecallSource.GRAPH` 已定义 |
| 配置 | `neo4j_*`、`graph_*` 默认关闭 |

用空对象而不是 `if settings.neo4j_enabled`，是因为条件判断会散落在每个
调用点，且几乎不会被测试覆盖；空对象把差异收敛在工厂一处。