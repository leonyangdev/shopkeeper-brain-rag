# 推荐阅读顺序

按数据流方向读，每一层只看它依赖的下一层，不会遇到「还没读到就用了」的情况。

> 下表是**完整链路落地后的阅读顺序**。阶段 0 只实现了第 1~3 层（`core/`、`config/`、`utils/`），以及图谱留空的 `storage/`、`knowledge_graph/`；其余模块随对应阶段补齐，顺序不变。

| 顺序 | 模块 | 先看哪个文件 | 要回答的问题 |
|---|---|---|---|
| 1 | `core/` | `enums.py` → `document.py` → `chunk.py` | 系统里有哪些实体？为什么字段这样设计？ |
| 2 | `config/` | `settings.py` | 哪些值可配置？消融开关怎么导出？ |
| 3 | `utils/` | `hashing.py` | 文档 ID 怎么生成？为什么哈希要分两种？ |
| 4 | `parsing/` | `base.py` → `pymupdf_parser.py` | PDF 怎么变成结构化文本？ |
| 5 | `chunking/` | `recursive.py` | 为什么切 500 字、重叠 80？ |
| 6 | `embedding/` | `bge_m3_embedder.py` | 一个模型怎么同时出两路向量？ |
| 7 | `storage/` | `milvus_store.py` | schema 为什么一次建齐？ |
| 8 | `retrieval/` | `dense.py` → `fusion/reciprocal_rank_fusion.py` | 为什么用 RRF 而不是加权求和？ |
| 9 | `rerank/` | `bge_reranker.py` | 精排为什么必要？代价是什么？ |
| 10 | `generation/` | `prompts.py` → `generator.py` | 引用与拒答怎么实现？ |
| 11 | `pipeline/` | `rag.py` | 各个能力怎么被串起来？ |
| 12 | `api/` | `app.py` → `stream/` | 怎么变成 HTTP 服务？ |

## 每章配一个动手练习

读完一层后，试着改一处并观察影响。这些改动都很小，但能验证你是否真的
理解了该层的职责边界：

- 改 `constants.py` 的 `DEFAULT_RRF_K` 为 1 和 60，对比融合结果的排序差异
- 把 `chunk_overlap` 从 80 改成 0，看跨段落问题是否开始答错
- 关掉 `ENABLE_SPARSE_RECALL`，看故障码类问题的命中率下降多少

## 学习型项目的读法

不要从 `api/` 往下读。入口文件只做参数校验与转发，真正的设计都在能力层。
先读 `core/`，因为领域模型决定了所有层的契约 —— 看懂了字段设计，
后面每个模块「为什么需要这些参数」就自明了。