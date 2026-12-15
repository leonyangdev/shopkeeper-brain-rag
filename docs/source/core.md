# 领域模型

`core/` 是全项目的地基，不依赖任何业务模块。读它的时候要问的不是「字段是什么」，
而是「为什么需要这个字段」。

## 文件与职责

| 文件 | 内容 |
|---|---|
| `enums.py` | 跨模块共享的枚举。全部继承 `str`，便于直接写入 Milvus 与 JSON |
| `document.py` | `ParsedDocument`（解析产物）与 `DocumentMetadata`（持久化元数据） |
| `chunk.py` | `Chunk` 与 `ChunkMetadata`，检索的最小单元 |
| `retrieval.py` | `RetrievedChunk`、`GraphPath`，召回结果与路径出处 |
| `product_scope.py` | `ProductScope` 保存适用手册及图谱起点，`matching_product_ids` 核对型号别名 |
| `evidence.py` | `EvidenceHop`、`EvidenceBudget`、`evidence_hops`，多跳证据需求 |
| `answer.py` | `Answer`、`Citation`，含引用校验 |
| `ablation.py` | `AblationConfig`，十六个消融开关。部署默认值从 `Settings` 注入 |
| `graph.py` | `Entity`、`Relation`、`ExtractionResult`，图谱预留 |

## 三个关键设计

### 1. 值对象全部 frozen

所有 dataclass 都加 `frozen=True`。一次检索过程中，某个切片被精排改写分数、
又被生成阶段复用，如果可变，很容易出现「同一对象在不同阶段值不同」的问题，
而这类问题几乎无法通过日志发现。

### 2. 解析产物与持久化元数据分开

`ParsedDocument` 只有「我抽出了哪些文本」，不含租户、权限、版本。
`DocumentMetadata` 才有业务字段。分开的原因：解析器不该关心业务，
存储层不该关心解析细节，两者的生命周期也不同。

### 3. 引用是结构化的

`Citation` 是对象，不是正文里的 `[1]` 字符串。这样 `Answer.validate_citations()`
可以断言「正文提到的每个编号都能映射到真实切片」，把幻觉挡在返回用户之前。

## 预留字段的位置

| 预留内容 | 所在位置 | 启用阶段 |
|---|---|---|
| `RecallSource.GRAPH` | `enums.py` | 阶段 5 |
| `RetrievedChunk.graph_paths` | `retrieval.py` | 阶段 5 |
| `ChunkMetadata.entity_ids` | `chunk.py` | 阶段 5 |
| `ChunkMetadata.parent_chunk_id` | `chunk.py` | 阶段 5（Small-to-Big） |
| `Entity` / `Relation` | `graph.py` | 阶段 5 |
| `enable_graph_recall` | `ablation.py` | 阶段 5 |
| `GraphPath.relation_chunk_ids` / `rerank_score` | `retrieval.py` | 阶段 5.1 |
| `enable_hop_aware_reranking` / `enable_evidence_completion` | `ablation.py` | 阶段 5.1 |
| `enable_self_correction` | `ablation.py` | 阶段 6 |

## 动手练习

打开 `core/retrieval.py`，把 `RetrievedChunk.rank` 删掉，然后思考：
`ReciprocalRankFusion` 还能不能工作？

答案是：不能。RRF 只用排名计算分数，不依赖原始分数。这个练习的目的是让人
意识到「为什么检索结果要同时保留 score 与 rank」—— 前者用于展示与调试，
后者用于融合。
