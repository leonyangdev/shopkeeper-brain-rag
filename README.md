# 掌柜智库

面向企业 IT 设备说明书的 RAG 知识库。给定一批 PDF 手册（商用 PC、笔记本、显示器、网关、测量仪器），用自然语言提问，得到**带页码引用**的答案；知识库里没有依据时明确拒答，不编造。

在线文档：<https://leonyangdev.github.io/shopkeeper-brain-rag/>

## 当前状态

**阶段 0 · 工程骨架与基础设施 —— 已完成**（tag `v0`）。

**阶段 1 · Indexing Pipeline —— 已完成。**

**阶段 2 · 最小问答闭环与检索基线 —— 已完成。**

**阶段 2.1 · MinerU 解析、最佳实践切片与图片增强 —— 已完成。**

阶段 1 交付：`uv` 工程（Python 3.12 + ruff + pytest）、Milvus 基础设施编排、`core/` 领域模型与 8 个消融开关、Graph 空对象预留、完整索引链路（PyMuPDF + RapidOCR 解析、标题感知切分、BGE-M3 向量化、Milvus 写入）、VitePress 文档站、`Makefile` 与 `.vscode` 一键启动。

阶段 1 实测：45 份 PDF → 38 份合并文档（6 组同内容多型号）→ 1497 个切片；8 份扫描件全部 OCR 成功并缓存；索引 doc_id 与评测集 38/38 对齐；schema 含 30 个字段（`entity_ids` / `sparse_vector` 等预留就位）；型号过滤与软删除过滤验证通过；79 项单元测试 + 4 项 Milvus 集成测试通过；`ruff check` 零告警。

阶段 2 交付：稠密召回 + N 路注册表、litellm 生成客户端、带引用与拒答的答案生成、图谱增强空对象、`RAGPipeline`、80 题检索指标（Recall@k / MRR / HitRate）、黄金 chunk pooling 标注、命令行问答与评测脚本。

阶段 2 实测：80 题完成 chunk 映射（67 题计分，q068 记录为图片覆盖缺口）；稠密基线 Recall@5 **0.4279**、MRR@10 **0.3366**、HitRate@5 **0.5075**，P95 检索延迟 **53.3ms**；dev 20 题生成质量 **15/20 正确**（12 条作答 + 3 条正确拒答）；`out_of_scope` 全部拒答；`RAGState.graph_context` 预留字段默认为空。

阶段 2.1 交付：38/38 份 PDF 全部 MinerU 解析（L420x 用 `standard + txt`，不回退旧 OCR）；`best_practice` 切片 300/30；Qwen2.5-VL 图片标题/描述 + MinIO，图片 URL 回写 Markdown；header 误判修复恢复 q018；q068 新增覆盖。

阶段 2.1 同题集实测（同一批 67 题、88 个黄金 chunk）：Recall@5 **0.4279 → 0.5075（+7.96 pp，+18.6%）**，MRR@10 **0.3366 → 0.3871（+15.0%）**，HitRate@5 **0.5075 → 0.5821（+7.46 pp）**；`table_figure` 提升最明显，`exact_code` 退化（45.83% → 33.33%）已记录，留待阶段 3 稀疏召回优化。

下一步：阶段 3 · 稀疏召回 + RRF 融合 + BGE 精排的单一变量消融。

## 快速开始

前置：Python 3.12、`uv`、Docker + Compose v2；本地已下载 BGE-M3 与 `bge-reranker-v2-m3`。Node.js 20+ / pnpm 10+ 仅在宿主机直接跑文档站时需要。完整清单见[环境准备](docs/guide/prerequisites.md)。

```bash
uv sync                                                  # 安装后端依赖
cp .env.example .env                                     # 配置，确认 HF_HOME 与 LLM_API_KEY

# 一键启动全部服务：Milvus + etcd + minio + Attu + 文档站
docker compose -f docker-compose.infra.yml up -d

uv run python scripts/check_models.py                    # 校验本地模型可加载、维度正确
uv run python scripts/ingest.py data/raw --recreate      # 建立索引（首次需数分钟）
```

VS Code 里按 `Cmd+Shift+B` 选「▶ 一键启动全栈（开发）」等价于上面的 `docker compose` 命令；`Cmd+Shift+P` →「■ 停止全部服务」停止。

启动后可直接访问：

| 地址 | 服务 |
|---|---|
| <http://localhost:5173> | 文档站（改 markdown 自动刷新） |
| <http://localhost:8001> | Attu —— Milvus 管理界面（已预置 `local-milvus` 连接） |
| <http://localhost:9001> | MinIO 控制台 |
| <http://localhost:19530> | Milvus（gRPC / REST） |

首次启动 Milvus 要初始化元数据，健康检查报红约 90 秒属正常，`docker compose -f docker-compose.infra.yml ps` 等到 `healthy` 即可。

环境自检：

```bash
uv run pytest -q                               # 单元测试
uv run pytest -q tests/integration -m integration   # Milvus 集成测试（需容器已启动）
uv run python scripts/check_milvus.py          # Milvus 连通性与稀疏向量支持
uv run python scripts/verify_eval_doc_ids.py   # 文档 ID 与评测集是否对齐
uv run python scripts/inspect_schema.py        # 索引结果、schema 与型号过滤检查
```

全部通过，说明本地环境与阶段 1 验收一致。

想在宿主机直接调文档站（而非容器）：先 `docker compose -f docker-compose.infra.yml stop docs` 让出 5173，再 `make docs-dev`，依赖需先 `cd docs && pnpm install`。

停止：`docker compose -f docker-compose.infra.yml down`（加 `-v` 连数据卷一起删）。

详细步骤、手动逐项启动与端口冲突排查见[快速启动文档](docs/guide/quick-start.md)，或本地跑起来后看 <http://localhost:5173/guide/quick-start>。

## 文档

- [文档站](docs/index.md) —— 快速启动、架构说明、源码阅读指引（`make docs-dev` 本地预览）
- [阶段 2.1 · MinerU 与切片升级](docs/phases/phase-2.1.md) —— v2.1 的解析、图片增强与同题集指标
- [PLAN.md](PLAN.md) —— 0~8 九阶段规划 + v2.1 迭代与验收标准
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
├── pipeline/        编排
├── evaluation/      评测
├── api/             HTTP 服务
└── utils/           日志、哈希、文本工具
```

阶段 1 已实现 `parsing/`、`chunking/`、`embedding/`、`storage/`（Milvus）与 `pipeline/indexing.py`；阶段 2 已实现 `retrieval/`（稠密）、`generation/`、`knowledge_graph/augmenter.py`、`pipeline/rag.py` 与 `evaluation/`；阶段 2.1 新增 MinerU 解析、`best_practice` 切片、`image_processing/` 与 `pipeline/image_enrichment.py`；融合、精排、查询理解、API 随阶段 3~4 落地。

## 阶段 2 常用命令

评测数据有生成顺序：**标注 → 检索基线 →（可选）生成判定**，跳步会直接报错。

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
