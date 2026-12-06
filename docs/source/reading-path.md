# 推荐阅读顺序

按数据流方向读，每一层只看它依赖的下一层，不会遇到「还没读到就用了」的情况。

> 下表是**完整链路落地后的阅读顺序**。阶段 1 已完成 `core/`、`config/`、
> `utils/`、`parsing/`、`chunking/`、`embedding/`、`storage/`（Milvus）以及
> `pipeline/indexing.py`；阶段 2 已完成 `retrieval/dense.py`、
> `retrieval/registry.py`、`generation/`、`pipeline/rag.py` 与
> `evaluation/`。阶段 2.1 新增 MinerU 解析、`best_practice` 切片、
> `image_processing/` 与图片增强；精排、API 随阶段 3~4 补齐，顺序不变。

| 顺序 | 模块 | 先看哪个文件 | 要回答的问题 |
|---|---|---|---|
| 1 | `core/` | `enums.py` → `document.py` → `chunk.py` | 系统里有哪些实体？为什么字段这样设计？ |
| 2 | `config/` | `settings.py` | 哪些值可配置？消融开关怎么导出？ |
| 3 | `utils/` | `hashing.py` | 文档 ID 怎么生成？为什么哈希要分两种？ |
| 4 | `parsing/` | `base.py` → `mineru_parser.py` → `pymupdf_parser.py` → `rapidocr_parser.py` → `auto_parser.py` | PDF 怎么变成结构化文本？MinerU 的 zip/middle_json 怎么用？ |
| 5 | `chunking/` | `base.py` → `recursive.py` → `best_practice.py` → `factory.py` | 两套切分策略差在哪？为什么 v2.1 用 300/30？ |
| 5.1 | `image_processing/` | `base.py` → `qwen_vl_describer.py` → `pipeline/image_enrichment.py` | 图片怎么变成可检索文本？为什么图片不单独成 chunk？ |
| 6 | `embedding/` | `bge_m3_embedder.py` | 一个模型怎么同时出两路向量？为什么要传本地快照路径？ |
| 7 | `storage/` | `milvus_store.py` | schema 为什么一次建齐？软删除与租户过滤为什么在存储层兜底？ |
| 8 | `pipeline/` | `indexing.py` | 文档 ID 怎么决定合并？为什么先删后写？ |
| 9 | `retrieval/` | `dense.py` → `registry.py` | 单路召回怎么做到可扩展成 N 路？ |
| 10 | `rerank/` | `bge_reranker.py` | 精排为什么必要？代价是什么？ |
| 11 | `generation/` | `prompts.py` → `generator.py` → `citation.py` | 引用与拒答怎么实现？ |
| 12 | `pipeline/` | `rag.py` | 各个能力怎么被串起来？开关在哪里生效？ |
| 13 | `evaluation/` | `retrieval_metrics.py` → `report.py` | 为什么指标要按维度拆？配置指纹有什么用？ |
| 14 | `api/` | `app.py` → `stream/` | 怎么变成 HTTP 服务？ |

## 每章配一个动手练习

读完一层后，试着改一处并观察影响。这些改动都很小，但能验证你是否真的
理解了该层的职责边界：

- 改 `constants.py` 的 `DEFAULT_RRF_K` 为 1 和 60，对比融合结果的排序差异
- 把 `chunk_overlap` 从 80 改成 0，看跨段落问题是否开始答错
- 把 `_REPEATED_HEADER_THRESHOLD` 从 3 改成 1，看 q018 的证据是否又被丢掉
- 关掉图片增强（`IMAGE_VISION_ENABLED=false`），看 q068 是否重新变成覆盖缺口
- 关掉 `ENABLE_SPARSE_RECALL`，看故障码类问题的命中率下降多少

## 学习型项目的读法

不要从 `api/` 往下读。入口文件只做参数校验与转发，真正的设计都在能力层。
先读 `core/`，因为领域模型决定了所有层的契约 —— 看懂了字段设计，
后面每个模块「为什么需要这些参数」就自明了。