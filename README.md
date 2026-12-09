# 掌柜智库

面向企业 IT 设备说明书的 RAG 知识库。给定一批 PDF 手册（商用 PC、笔记本、显示器、网关、测量仪器），用自然语言提问，得到**带页码引用**的答案；知识库里没有依据时明确拒答，不编造。

在线文档：<https://leonyangdev.github.io/shopkeeper-brain-rag/>

## 当前状态

**阶段 0 · 工程骨架与基础设施 —— 已完成**（tag `v0`）。

**阶段 1 · Indexing Pipeline —— 已完成。**

**阶段 2 · 最小问答闭环与检索基线 —— 已完成。**

**阶段 2.1 · MinerU 解析、最佳实践切片与图片增强 —— 已完成。**

**阶段 3 · 检索增强与消融实验 —— 已完成**（tag `v3`）。

阶段 1 交付：`uv` 工程（Python 3.12 + ruff + pytest）、Milvus 基础设施编排、`core/` 领域模型与 8 个消融开关、Graph 空对象预留、完整索引链路（PyMuPDF + RapidOCR 解析、标题感知切分、BGE-M3 向量化、Milvus 写入）、VitePress 文档站、`Makefile` 与 `.vscode` 一键启动。

阶段 1 实测：45 份 PDF → 38 份合并文档（6 组同内容多型号）→ 1497 个切片；8 份扫描件全部 OCR 成功并缓存；索引 doc_id 与评测集 38/38 对齐；schema 含 30 个字段（`entity_ids` / `sparse_vector` 等预留就位）；型号过滤与软删除过滤验证通过；79 项单元测试 + 4 项 Milvus 集成测试通过；`ruff check` 零告警。

阶段 2 交付：稠密召回 + N 路注册表、litellm 生成客户端、带引用与拒答的答案生成、图谱增强空对象、`RAGPipeline`、80 题检索指标（Recall@k / MRR / HitRate）、黄金 chunk pooling 标注、命令行问答与评测脚本。

阶段 2 实测：80 题完成 chunk 映射（67 题计分，q068 记录为图片覆盖缺口）；稠密基线 Recall@5 **0.4279**、MRR@10 **0.3366**、HitRate@5 **0.5075**，P95 检索延迟 **53.3ms**；dev 20 题生成质量 **15/20 正确**（12 条作答 + 3 条正确拒答）；`out_of_scope` 全部拒答；`RAGState.graph_context` 预留字段默认为空。

阶段 2.1 交付：38/38 份 PDF 全部 MinerU 解析（L420x 用 `standard + txt`，不回退旧 OCR）；`best_practice` 切片 300/30；Qwen2.5-VL 图片标题/描述 + MinIO，图片 URL 回写 Markdown；header 误判修复恢复 q018；q068 新增覆盖。

阶段 2.1 同题集实测（同一批 67 题、88 个黄金 chunk）：Recall@5 **0.4279 → 0.5075（+7.96 pp，+18.6%）**，MRR@10 **0.3366 → 0.3871（+15.0%）**，HitRate@5 **0.5075 → 0.5821（+7.46 pp）**；`table_figure` 提升最明显，`exact_code` 退化（45.83% → 33.33%）已记录；阶段 3 复核发现其中相当一部分来自 MPS/ef 评测环境，重基线后为 62.50%。

阶段 3 交付：BGE-M3 稀疏召回 + RRF 融合 + BGE cross-encoder 精排 + LLM 查询改写 + HyDE；`eval_retrieval.py --matrix` 一键跑 A~F 六组单一变量实验；`backfill_sparse_vectors.py` 给旧索引回填稀疏向量；`build_trend_report.py` 输出可直接绘图的 `trend.csv` / `trend.json`。

阶段 3 实测（同一批 67 题，统一 CPU 查询嵌入 + `DENSE_SEARCH_EF=512`）：

| 组 | 累计配置 | Recall@5 | MRR@10 | HitRate@5 | 延迟 mean |
|---|---|---:|---:|---:|---:|
| A | 稠密基线 | 55.97% | 0.4379 | 64.18% | 92 ms |
| B | A + 稀疏召回 | **60.70%** | 0.4467 | 68.66% | 177 ms |
| C | B + RRF 融合 | 59.95% | 0.4283 | 67.16% | 177 ms |
| D | C + 精排 | **67.91%** | **0.5565** | **76.12%** | 2.35 s |
| E | D + 查询改写 | 66.42% | 0.5472 | 74.63% | 3.35 s |
| F | D + HyDE | 66.42% | 0.5117 | 73.13% | 6.84 s |

关键结论：稀疏召回便宜且有效（+4.73 pp）；RRF 默认没有跑赢简单交错；精排单项增益最大（+7.96 pp）但延迟约 13 倍；查询改写当前语料无收益；HyDE 对 `single_hop` 有效却让 `exact_code` 从 75.00% 掉到 45.83%。**推荐默认配置为 D**，低延迟场景用 B。完整报告见[阶段 3 · 检索增强与消融](docs/phases/phase-3.md)。

> v2.1 的 50.75% 是历史环境（MPS 查询嵌入 + 默认 ef）下的数字；A 的 55.97% 是统一到 CPU + `ef=512` 后的重新基线，**不是阶段 3 的技术增益**。阶段 3 的增量只看 A → B → C → D → E/F。

**阶段 4 · API 服务与前端联调 —— 已完成。**

阶段 4 交付：FastAPI 工厂与 4 组路由（健康检查 / 文档管理 / 问答 / 检索调试）、统一错误体与 `trace_id`、AI SDK UI Message Stream Protocol 适配、上传异步索引与去重、Next.js 16 + AI SDK 7 前端（对话 / 文档 / 检索调试三页）、AI Elements 风格的引用与检索过程组件。

阶段 4 实测：Swagger `/docs` 与 ReDoc 可访问；真实 Milvus + 本地模型 + LLM 完成「上传 → 索引 → 提问 → 流式 → 引用」闭环；重复上传返回 409；前端 `typecheck` / `build` 通过；后端 **199 项测试**通过；D 配置检索 Recall@5 **68.38%**，与阶段 3 一致。完整说明见[阶段 4 · API 与前端](docs/phases/phase-4.md)。

**阶段 5 · Graph RAG（知识图谱与多跳召回） —— 已完成。**

阶段 5 交付：`knowledge_graph/` 全套能力（封闭 schema + LLM 抽取 + 文档级型号锚点 + 实体链接 + 关系链增强）、Neo4j 存储、`retrieval/graph.py` 第三路召回、索引阶段写图并回填 `entity_ids`、调试页关系链可视化。

阶段 5 实测：45 文件 → 38 文档、2,592 切片，0 失败；图谱 **2,862 实体 / 4,028 关系**，切片实体覆盖 **98.1%**；抽取 1,241 次调用，实际费用 ≈ **¥2.36**；D → G 单一变量对比 Recall@5 **68.38% → 69.85%（+1.47 pp）**、HitRate@5 **76.47% → 77.94%**，`single_hop` +3.12 pp，`multi_hop` 无提升（原因见阶段页）。后端 **294 项测试**通过。完整说明见[阶段 5 · 知识图谱](docs/phases/phase-5.md)。

**阶段 6 · Agentic RAG（LangGraph 自修正闭环） —— 已完成。**

阶段 6 交付：`orchestration/` 编排层（`AgentState` 只放原始类型 + `AgentRunContext` 承载重对象、七个独立节点、唯一条件路由、进程级 `InMemorySaver`、`build_rag_graph()`）、`RAGPipeline` 抽出 `recall` / `rank` 并支持图执行（对外接口不变、开关关闭即回退直线）、带历史与失败提示的 `rewrite_with_context`、节点级可追踪日志、评测矩阵 H 组与「平均 LLM 调用 / P95 延迟 / 拒答率」三列。

阶段 6 实测：80 题 G → H 单一变量，机制全部达标（重试 ≤ 2 次、耗尽必拒答、逐节点可追踪、`thread_id` 多轮记忆生效、关闭开关行为与阶段 5 一致），但**指标未提升**：Recall@5 **69.85% → 67.65%（−2.20 pp）**，`multi_hop` 持平，`exact_code` +4.17 pp；代价为平均 LLM 调用 **0.70** 次、平均检索轮次 **1.70**、P95 **2943 → 14784 ms**、拒答率 **35%**。28 道重试题全部拒答且多轮 `top_score` 与候选数完全相同，说明瓶颈在质量判据校准与改写策略而非图结构。根因与下一步见[阶段 6 · Agentic RAG](docs/phases/phase-6.md)。后端 **323 项测试**通过。

**阶段 7 · RAGAS 评测与调优 —— 已完成（含未达标项）。**

阶段 7 交付：`evaluation/ragas_runner.py`（四指标评分、本地 BGE-M3 embedding 适配、裁判与结果汇总）、`scripts/evaluate.py`（一键跑题、评分、落盘与多轮对比）、`evaluation/report.py` 的 JSON / Markdown / 对比报告，以及 `/metrics` 看板的 RAGAS 逐轮区块。

阶段 7 实测：dev 20 题做 3 轮调优（型号一致性规则、逐句依据规则、跨资料综合变体），忠实度 **0.8131 → 0.8546**，`out_of_scope` 拒答率 **66.67% → 100%**；第三轮变体跌到 0.7875 已回退。test 60 题最终验收：忠实度 **0.7389**、上下文召回率 **0.7725**，两项未达 PLAN 目标（≥0.85 / ≥0.80），原因与后续计划见[阶段 7 实现笔记](docs/phases/phase-7.md)。后端 **336 项测试**通过。

下一步：阶段 8 · 容器化编排、文档完善与收尾。

## 快速开始

前置：Python 3.12、`uv`、Docker + Compose v2；本地已下载 BGE-M3 与 `bge-reranker-v2-m3`。Node.js 20+ / pnpm 10+ 仅在宿主机直接跑文档站时需要。完整清单见[环境准备](docs/guide/prerequisites.md)。

```bash
uv sync                                                  # 安装后端依赖
cp .env.example .env                                     # 配置，确认 HF_HOME 与 LLM_API_KEY

# 一键启动全部服务：Milvus + etcd + minio + Attu + 文档站
docker compose -f docker-compose.infra.yml up -d

uv run python scripts/check_models.py                    # 校验本地模型可加载、维度正确
uv run python scripts/ingest.py data/raw --recreate      # 建立索引（首次需数分钟）

# 启动后端与前端（两个终端，或 VS Code 一键启动）
make api                                                 # http://localhost:8000/docs
make frontend-install && make frontend                   # 首次安装依赖；http://localhost:3000
```

VS Code 里按 `Cmd+Shift+B` 选「▶ 一键启动全栈（开发）」会并行启动基础设施、后端与前端；`Cmd+Shift+P` →「■ 停止全部服务」停止。

启动后可直接访问：

| 地址 | 服务 |
|---|---|
| <http://localhost:3000> | 前端（对话 / 文档管理 / 检索调试） |
| <http://localhost:8000/docs> | 后端 Swagger UI |
| <http://localhost:5173> | 文档站（改 markdown 自动刷新） |
| <http://localhost:8001> | Attu —— Milvus 管理界面（已预置 `local-milvus` 连接） |
| <http://localhost:9001> | MinIO 控制台 |
| <http://localhost:19530> | Milvus（gRPC / REST） |

首次启动 Milvus 要初始化元数据，健康检查报红约 90 秒属正常，`docker compose -f docker-compose.infra.yml ps` 等到 `healthy` 即可。

环境自检：

```bash
uv run pytest -q                               # 全量测试（含 Milvus 集成，需容器已启动）
uv run pytest -q tests/integration -m integration   # 只跑 Milvus 集成测试
uv run python scripts/check_milvus.py          # Milvus 连通性与稀疏向量支持
uv run python scripts/verify_eval_doc_ids.py   # 文档 ID 与评测集是否对齐
uv run python scripts/inspect_schema.py        # 索引结果、schema 与型号过滤检查
cd frontend && npm run typecheck && npm run build   # 前端类型与生产构建
```

如果 Mac 上开了系统代理但代理进程未启动，gRPC / httpx 可能把 `localhost:19530` 或 LLM 域名也走代理并报 `Connection refused`。后端已默认让本机 Milvus 与 `LLM_BASE_URL` 域名绕过代理（`LLM_BYPASS_PROXY=true`）；若仍遇到连接失败，可临时去掉代理环境变量：`env -u http_proxy -u https_proxy -u all_proxy uv run pytest -q`。

全部通过，说明本地环境与阶段 4 的验收结果一致。

想在宿主机直接调文档站（而非容器）：先 `docker compose -f docker-compose.infra.yml stop docs` 让出 5173，再 `make docs-dev`，依赖需先 `cd docs && pnpm install`。

停止：`docker compose -f docker-compose.infra.yml down`（加 `-v` 连数据卷一起删）。

详细步骤、手动逐项启动与端口冲突排查见[快速启动文档](docs/guide/quick-start.md)，或本地跑起来后看 <http://localhost:5173/guide/quick-start>。

## 文档

- [文档站](docs/index.md) —— 快速启动、架构说明、源码阅读指引（`make docs-dev` 本地预览）
- [阶段 7 · RAGAS 评测](docs/phases/phase-7.md) —— 四项指标口径、三轮调优记录与 test 验收结果
- [阶段 6 · Agentic RAG](docs/phases/phase-6.md) —— 自修正闭环、质量判据设计与 G→H 实测结果（含负结果分析）
- [阶段 5 · 知识图谱](docs/phases/phase-5.md) —— schema、抽取流程、三路召回与 A~G 验收数据
- [知识图谱架构](docs/architecture/knowledge-graph.md) —— 封闭 schema、锚点、缓存与降级的设计取舍
- [阶段 4 · API 与前端](docs/phases/phase-4.md) —— 接口契约、SSE 协议、文档管理与前端联调
- [API 与流式协议](docs/source/api-stream.md) —— 源码阅读：组合根、错误归一、线程泵
- [阶段 3 · 检索增强与消融](docs/phases/phase-3.md) —— A~F 矩阵、分维度指标、推荐配置与趋势数据
- [阶段 2.1 · MinerU 与切片升级](docs/phases/phase-2.1.md) —— v2.1 的解析、图片增强与同题集指标
- [PLAN.md](PLAN.md) —— 0~8 九阶段规划 + v2.1/v3 迭代与验收标准
- [AGENTS.md](AGENTS.md) —— 开发规则总纲（分层、注释、提交、消融开关、评测集）

## 目录

```
src/shopkeeper_brain/
├── core/            领域模型（不依赖业务模块）
├── config/          配置
├── parsing/         文档解析
├── chunking/        切片
├── image_processing/ 图片理解与描述
├── embedding/       向量化
├── storage/         向量库与图数据库
├── retrieval/       召回与融合
├── rerank/          精排
├── query/           查询理解
├── knowledge_graph/ 知识图谱
├── generation/      答案生成
├── orchestration/   Agentic RAG 状态图（阶段 6）
├── pipeline/        编排
├── evaluation/      评测
├── api/             HTTP 服务
└── utils/           日志、哈希、文本工具

frontend/            Next.js 16 前端（对话 / 文档管理 / 检索调试）
```

阶段 1 已实现 `parsing/`、`chunking/`、`embedding/`、`storage/`（Milvus）与 `pipeline/indexing.py`；阶段 2 已实现 `retrieval/`（稠密）、`generation/`、`knowledge_graph/augmenter.py`、`pipeline/rag.py` 与 `evaluation/`；阶段 2.1 新增 MinerU 解析、`best_practice` 切片、`image_processing/` 与 `pipeline/image_enrichment.py`；阶段 3 已实现 `retrieval/sparse.py`、`retrieval/fusion/`、`rerank/`、`query/`，索引阶段开始写入稀疏向量；阶段 4 已实现 `api/`（FastAPI、SSE 适配、文档管理）与 `frontend/`；阶段 5 已实现 `knowledge_graph/` 全链路（schema、LLM 抽取、实体链接、持久化包装）、`storage/neo4j_store.py` 与 `retrieval/graph.py`，索引阶段写图并回填 `entity_ids`，自修正留到阶段 6；阶段 6 新增 `orchestration/` 自修正状态图；阶段 7 新增 `evaluation/ragas_runner.py` 与 `scripts/evaluate.py`，补齐生成质量评测。

## 检索评测常用命令

评测数据有生成顺序：**标注 → 检索基线 → 消融矩阵 →（可选）生成判定**，跳步会直接报错。

```bash
# 端到端问答（答案 + 页码引用）
uv run python scripts/query.py "在 CB304n 的管理页面，怎么把现在的配置另存成文件？"

# 1. 生成黄金 chunk 标注（零 LLM 成本；产物 retrieval_set.jsonl）
uv run python scripts/annotate_eval_set.py

# 2. 生成 v2.0 稠密基线报告（依赖上一步的 retrieval_set.jsonl）
uv run python scripts/eval_retrieval.py \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction \
  --output data/eval/reports/baseline_phase2.json

# 2.1 生成 v2.1 同题集报告（同一批 67 题）
uv run python scripts/eval_retrieval.py \
  --ids-file data/eval/annotation/v2_scored_ids.txt \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction \
  --output data/eval/reports/v2.1_common67.json

# 2.2 旧索引首次启用稀疏召回：回填 sparse_vector（不重新解析/切片）
uv run python scripts/backfill_sparse_vectors.py

# 2.3 阶段 3 A~F 消融矩阵（CPU 查询嵌入保证可复现，MPS 精排保证速度）
EMBEDDING_DEVICE=cpu RERANK_DEVICE=mps \
uv run python scripts/eval_retrieval.py --matrix \
  --ids-file data/eval/annotation/v2_scored_ids.txt \
  --top-k 20 \
  --output-dir data/eval/reports/phase3

# 2.4 生成趋势图数据（trend.csv / trend.json）
uv run python scripts/build_trend_report.py

# 3. 生成质量人工判定辅助（可选；会调用云端 LLM 并产生费用）
uv run python scripts/eval_generation.py --split dev \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction
```

`data/eval/` 下有两类文件，删除前务必区分：`dataset_v1.jsonl`（题目母本）与 `annotation/known_gaps.json`（人工复核结论）是**手工资产，脚本无法重建**；其余 `retrieval_set.jsonl`、`annotation/pooling_audit.jsonl`、`reports/*.json`、`generation/*` 都是生成物，可删后按上面顺序重跑。完整重建步骤、前置条件与常见报错见 [data/eval/README.md](data/eval/README.md#删除后如何重建按顺序执行)。

## 术语

| 术语 | 含义 |
|---|---|
| Indexing Pipeline | 文档 → 解析 → 切片 → 向量化 → 入库（写路径） |
| Retrieval & Generation Pipeline | 提问 → 召回 → 融合 → 精排 → 生成（读路径） |
