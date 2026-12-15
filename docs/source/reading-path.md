# 推荐阅读顺序

按数据流方向读，每一层只看它依赖的下一层，不会遇到「还没读到就用了」的情况。

> 下表是**完整链路落地后的阅读顺序**。阶段 1 已完成 `core/`、`config/`、
> `utils/`、`parsing/`、`chunking/`、`embedding/`、`storage/`（Milvus）以及
> `pipeline/indexing.py`；阶段 2 已完成 `retrieval/dense.py`、
> `retrieval/registry.py`、`generation/`、`pipeline/rag.py` 与
> `evaluation/`；阶段 2.1 新增 MinerU 解析、`best_practice` 切片、
> `image_processing/` 与图片增强；阶段 3 新增 `retrieval/sparse.py`、
> `retrieval/fusion/`、`rerank/`、`query/` 与 A~F 消融矩阵；阶段 4 新增
> `api/`（FastAPI、SSE 协议适配、文档管理）与 `frontend/`（Next.js 16、
> AI SDK、AI Elements）；阶段 5 新增 `knowledge_graph/`、`storage/neo4j_store.py`
> 与 `retrieval/graph.py`；阶段 5.1 新增 `core/evidence.py`、
> `pipeline/evidence.py` 与 `retrieval/factory.py`。阶段 5.2 将三路召回的公共装配收在
> `pipeline/factory.py`，可跟着[一段图谱证据怎样进入前五](/architecture/graph-ranking)读一次完整检索。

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
| 9 | `retrieval/` | `dense.py` → `sparse.py` → `fusion/reciprocal_rank_fusion.py` → `registry.py` | 稠密与稀疏怎么各自召回？RRF 为什么只看排名？ |
| 9.1 | `knowledge_graph/` | `schema.py` → `llm_extractor.py` → `persisting_extractor.py` → `entity_linker.py` → `retrieval/graph.py` | 封闭 schema 的取舍是什么？为什么型号锚点要挂全篇？单条关系违规为什么不能整窗作废？ |
| 9.2 | `core/evidence.py` → `pipeline/evidence.py` | `evidence_hops` → `select_hop_evidence` → `complete_context` | 多跳题怎么拆成证据需求？为什么打分文本可以和引用切片分开？ |
| 9.3 | 型号目录 | `core/product_scope.py` → `MilvusVectorStore.resolve_product_scope` | 文件名没有用户所问的型号时，如何找到共用手册和真实图节点？ |
| 10 | `rerank/` | `base.py` → `bge_reranker.py` → `noop.py` → `factory.py` | 精排为什么必要？代价是什么？关闭时怎么降级？ |
| 10.1 | `query/` | `base.py` → `llm_rewriter.py` → `hypothetical_document.py` → `factory.py` | 改写与 HyDE 改的是哪一步？失败后怎么回退？ |
| 10.2 | 证据排序 | `pipeline/contextual_reranking.py` → `pipeline/graph_coverage.py` → `RAGPipeline._rank_evidence_pass` | 为什么保留完整精排名次？互补证据凭什么进入上下文？ |
| 11 | `generation/` | `prompts.py` → `generator.py` → `citation.py` | 引用与拒答怎么实现？ |
| 12 | `pipeline/` | `rag.py` | 改写 → 召回 → 融合 → 精排怎么串？开关在哪里生效？ |
| 13 | `evaluation/` | `retrieval_metrics.py` → `report.py` | 为什么指标要按维度拆？配置指纹有什么用？ |
| 14 | `api/` | `app.py` → `deps.py` → `errors.py` → `stream/` | 怎么变成 HTTP 服务？SSE 协议与线程泵怎么配合？ |
| 15 | `frontend/` | `app/page.tsx` → `lib/api.ts` → `components/ai-elements/` | `useChat` 怎么消费后端流？引用与检索过程怎么渲染？ |
| 16 | `orchestration/` | `contracts.py` → `state.py` → `nodes/` | 自修正重试如何复用同一份召回和排序逻辑？ |

## 每章配一个动手练习

读完一层后，试着改一处并观察影响。这些改动都很小，但能验证你是否真的
理解了该层的职责边界：

- 改 `constants.py` 的 `DEFAULT_RRF_K` 为 1 和 60，对比融合结果的排序差异
- 把 `chunk_overlap` 从 80 改成 0，看跨段落问题是否开始答错
- 把 `_REPEATED_HEADER_THRESHOLD` 从 3 改成 1，看 q018 的证据是否又被丢掉
- 关掉图片增强（`IMAGE_VISION_ENABLED=false`），看 q068 是否重新变成覆盖缺口
- 关掉 `ENABLE_SPARSE_RECALL`，看故障码类问题的命中率下降多少
- 把 `RRF_K` 从 60 改到 10，对比 RRF 与「按名次交错」的 Recall@5
- 关掉 `ENABLE_RERANK`，看质量掉多少、延迟降多少，判断精排是否值回票价
- 关掉 `ENABLE_GRAPH_RECALL`，对比 D 与 G 的 `single_hop` 与 `multi_hop` 指标
- 关掉 `ENABLE_HOP_AWARE_RERANKING`，看多跳题的前五证据完整率如何变化
- 关掉 `ENABLE_EVIDENCE_COMPLETION`，看拆开的表头与数据行是否又掉出上下文
- 在开发集上只关闭 `ENABLE_GRAPH_COVERAGE`，对比 q045 的 `gold_ranks.semantic` 与 `gold_ranks.final`，验证变化发生在哪一步
- 只对 `single_hop` 开 `ENABLE_HYPOTHETICAL_DOCUMENT`，看 `exact_code` 是否如预期崩掉
- 在调试页关闭 `ENABLE_RERANK`，观察 `contexts` 顺序与 `elapsed_ms` 的变化
- 把 `api/stream/adapter.py` 的文本增量改成一次性发送，观察前端流式光标与停止按钮行为
- 重复上传同一份 PDF，确认返回 `DUPLICATE_DOCUMENT` 而不是静默成功

## 学习型项目的读法

不要从 `api/` 往下读。入口文件只做参数校验与转发，真正的设计都在能力层。
先读 `core/`，因为领域模型决定了所有层的契约 —— 看懂了字段设计，
后面每个模块「为什么需要这些参数」就自明了。
