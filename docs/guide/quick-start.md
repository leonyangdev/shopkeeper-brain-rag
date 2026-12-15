# 快速启动

在线文档：<https://leonyangdev.github.io/shopkeeper-brain-rag/>

本地开发有两条路，任选其一：

- **一键启动** —— 日常开发用，一条命令拉起全部服务
- **手动逐项启动** —— 只想跑某一环、或某一步报错需要单独排查时用

无论走哪条路，下面的「前置准备」都要先做一遍。

## 前置准备

### 1. 安装依赖

```bash
uv sync                              # 后端依赖（含 uv.lock 锁定的版本）
```

文档站的依赖装在容器里，走一键启动时不需要本地 `pnpm install`。只有想在宿主机直接跑 `pnpm run docs:dev` 时才需要装一次：

```bash
cd docs && pnpm install && cd ..
```

### 2. 准备配置

```bash
cp .env.example .env
```

`.env` 里必须确认两项：

| 变量 | 说明 |
|---|---|
| `HF_HOME` | 指向本地 HuggingFace 缓存目录，BGE 模型从这里加载 |
| `LLM_API_KEY` | 模型服务密钥，阶段 6 生成答案时才用到 |

### 3. 校验本地模型

```bash
uv run python scripts/check_models.py
```

确认三件事：BGE-M3 能同时输出 1024 维稠密向量与稀疏权重、重排序模型能区分相关与无关段落、模型加载全程不联网。

这一步失败说明 `HF_HOME` 指错了，后面所有检索都会跟着失败，先修它。

### 4. 建立索引

先启动下文的基础设施。需要 GraphRAG 时，在首次建库前完成[图谱配置](#阶段-5-图谱-可选)。已有同版索引的环境请跳过重建。以下示例适用于空库或明确需要重建的环境。

```bash
uv run python scripts/ingest.py data/raw --recreate
```

v2.1 的 `.env` 使用 `PARSER_STRATEGY=mineru`、`CHUNK_STRATEGY=best_practice`
与 `IMAGE_VISION_ENABLED=true`：38 份文档全部走 MinerU，图片由 Qwen2.5-VL
生成标题/描述并上传 MinIO。首次运行需要本机已安装 `mineru-kit` 并下载
`standard` 档模型；L420x 会自动使用 MinerU 的 `txt` 模式，不会回退旧 OCR。

阶段 1 之后必做这一步：Milvus 里没有数据，检索与问答都无从谈起。

| 命令 | 用途 |
|---|---|
| `--recreate` | 删除并重建 collection，schema 变更或全量重灌时用 |
| 不带参数 | 增量索引；同一文档先删后写，重复执行不会产生重复数据 |
| `--dry-run` | 只解析与切片，不加载模型、不写库，用于快速检查解析质量 |
| `--no-ocr` | 跳过扫描件，只重建文字层部分 |
| `--limit 5` | 只处理前 5 个文件，冒烟测试用 |

首次全量索引耗时较长：38 份文档全部走 MinerU，约 2592 个切片要做向量化，
图片还要过本地视觉模型并上传 MinIO。
OCR 结果会缓存到 `data/parsed/`，之后重建索引不会重新识别扫描件。

确认入库结果：

```bash
uv run python scripts/inspect_schema.py
```

它会打印字段清单、索引、切片数、文档数与抽样切片，并检查
G540 / S520 Gen2 / S540 三个型号的过滤是否有命中。

## 方式一：一键启动

### VS Code

按 `Cmd+Shift+B`，或 `Cmd+Shift+P` → `Tasks: Run Task` → **「▶ 一键启动全栈（开发）」**。

各服务的输出分在独立终端面板里，互不干扰。要停止按 `Cmd+Shift+P` → **「■ 停止全部服务」**。

> **当前阶段说明**：阶段 0 与阶段 1 已完成，仓库里还没有 `api/` 与 `frontend/`，一键启动拉起的是**全部容器**（Milvus、etcd、minio、Attu、文档站）。后端在阶段 4、前端在阶段 8 完成后，把它们加进该任务的 `dependsOn` 即可。

### 命令行

```bash
docker compose -f docker-compose.infra.yml up -d    # 全部服务，含文档站
```

等价于 `make infra-up`。启动后打开 <http://localhost:5173> 就是本站。

## 方式二：手动逐项启动

分四个终端，需要哪个开哪个。

### 终端 1 · 基础设施

```bash
docker compose -f docker-compose.infra.yml up -d
```

首次启动 Milvus 要初始化元数据，健康检查报红约 90 秒属正常。等待就绪：

```bash
docker compose -f docker-compose.infra.yml ps
```

`etcd`、`minio`、`milvus` 三个显示 `healthy`、`attu` 显示 `Up` 即可继续（Attu 无健康检查）。

单个服务出问题时看它的日志：

```bash
docker compose -f docker-compose.infra.yml logs -f milvus
```

### 终端 2 · 后端 API

在仓库根目录运行以下命令。

```bash
uv run uvicorn shopkeeper_brain.api.app:app --reload --host 0.0.0.0 --port 8000
```

启动成功后访问 <http://localhost:8000/docs> 查看 Swagger。

### 终端 3 · 前端

安装锁定版本后启动 Next.js。调试页用于跟踪单次检索，指标页读取已归档的评测结果。

```bash
cd frontend && npm ci && npm run dev
```

### 终端 4 · 文档站

一键启动已把文档站放进容器，通常不需要这一步。只有在宿主机直接跑、想用热更新调试 `.vitepress/config.mts` 时才需要：

```bash
docker compose -f docker-compose.infra.yml stop docs   # 先让出 5173 端口
make docs-dev                                          # 前台运行，Ctrl+C 停止
```

容器与本地两种方式都占 5173，忘记停容器会报 `EADDRINUSE`。

## 发布到 GitHub Pages

文档站由 `.github/workflows/docs-pages.yml` 自动发布：推送到 `main` 且改动
`docs/**`、`data/eval/reports/graph_ranking/**` 或工作流文件时触发，也可以到 Actions 页面手动运行。

首次启用需要在仓库 **Settings → Pages → Build and deployment** 把 Source
设为 **GitHub Actions**。之后每次发布完成，地址是：

```text
https://<用户名>.github.io/<仓库名>/
```

工作流通过 `DOCS_BASE` 注入仓库名前缀，不要把它写死进配置 —— 仓库改名或
fork 后，写死的前缀会让所有资源 404。

## 端口占用

同时开全部服务时用到的端口，冲突时按这张表排查：

| 端口 | 服务 | 说明 |
|---:|---|---|
| 19530 | Milvus | gRPC（pymilvus）与 REST（Attu）共用 |
| 9091 | Milvus | 健康检查与指标 |
| 9001 | MinIO | 对象存储控制台 |
| 8001 | Attu | Milvus Web 管理界面 |
| 8000 | 后端 API | 阶段 4 起 |
| 3000 | 前端 | [检索调试](http://localhost:3000/debug) · [指标看板](http://localhost:3000/metrics) |
| 7474 / 7687 | Neo4j | Browser 与 Bolt |
| 5173 | 文档站 | VitePress |

## Attu 管理界面

<http://localhost:8001> 可以直接看 collection 结构、执行检索、核对入库结果，不用写代码。

**Milvus 连接已预置**，不需要手填地址。Attu 启动时读取 `MILVUS_ADDRESS` 并写入一条名为 `local-milvus` 的默认连接，日志中会打印：

```text
[seed] Default connection created: local-milvus → milvus:19530/default
```

首次访问只需创建 Attu 自身的管理员账号并登录。这个账号与 Milvus 鉴权无关 —— 本地 Milvus 未开启鉴权，所以不需要填 Milvus 用户名密码。账号请自己记牢。

## 验证环境是否正常

```bash
uv run pytest -q                    # 单元测试（日志默认实时输出）
uv run pytest -q tests/integration -m integration   # Milvus 与 PostgreSQL 集成测试（需容器已启动）
uv run python scripts/check_milvus.py      # Milvus 连通性与稀疏向量支持
uv run python scripts/verify_eval_doc_ids.py   # 文档 ID 与评测集是否对齐
uv run python scripts/inspect_schema.py    # 索引结果与 schema 检查
```

全绿说明本地环境与阶段 3 的验收结果一致；v2.1 的解析/切片验收见
[阶段 2.1](/phases/phase-2.1)，阶段 3 的检索消融见
[阶段 3](/phases/phase-3)。

## 阶段 3 检索消融

旧索引（阶段 1/2 灌入）没有稀疏向量，先回填一次；回填只重算 `sparse_vector`，
不重新解析、不重新切片，`chunk_id` 与黄金标注保持不变：

```bash
uv run python scripts/backfill_sparse_vectors.py
```

下面用开发集复查 A 到 F 的旧消融矩阵。显式指定组名，避免额外执行图谱和自修正组。E 与 F 会调用大模型，若只验证本地检索，可以删去这两个组名。

```bash
EMBEDDING_DEVICE=cpu RERANK_DEVICE=mps \
uv run python scripts/eval_retrieval.py --split dev --matrix \
  --groups A_dense_baseline,B_sparse,C_rrf,D_rerank,E_query_rewrite,F_hyde \
  --top-k 20 --output-dir /tmp/phase3-dev
```

输出目录包含各组 JSON 和矩阵汇总。没有 MPS 时可把 `RERANK_DEVICE` 改成 `cpu`。跨设备比较时应检查名次差异，开发集与历史 67 题的分数也应分开阅读。

## 阶段 5 图谱（可选）

默认 `NEO4J_ENABLED=false`，只运行向量召回也能使用手册范围和精排语境。验证 GraphRAG 需要已有可查询的图谱，并且图谱的出处能对应当前 Milvus 切片。先启动 Neo4j。

```bash
docker compose -f docker-compose.infra.yml up -d neo4j
```

在 `.env` 中设定以下选项。目录匹配、精排语境和图谱覆盖都有独立开关。

```dotenv
NEO4J_ENABLED=true
ENABLE_GRAPH_RECALL=true
GRAPH_RETRIEVAL_STRATEGY=provenance
ENABLE_PRODUCT_SCOPE=true
ENABLE_CONTEXTUAL_RERANKING=true
ENABLE_GRAPH_COVERAGE=true
ENABLE_HOP_AWARE_RERANKING=true
ENABLE_EVIDENCE_COMPLETION=true
```

新环境先开启图存储再建立索引。默认 `GRAPH_EXTRACT_STRATEGY=rules` 使用本地规则，选择 `llm` 才会调用模型抽取图谱，图片增强的费用另计。已有可用索引可直接查询。切勿为了试用排序而执行 `--recreate`，它会删除并重建集合。

```bash
uv run python scripts/eval_retrieval.py --split dev --top-k 20 \
  --disable query_rewrite hypothetical_document self_correction \
  --output /tmp/graph-ranking-dev.json
```

在[检索调试页](http://localhost:3000/debug)复查一道开发集多跳题，可以按以下步骤操作。

1. 点击「从题库选择」，把「全部题集」切到「开发集」，再选「多跳推理」。输入 `q045` 或 `UT71`，核对题型和题面后点选。选题只会填入问题，仍可手动编辑。
2. 打开「使用检索评测预算」，稠密召回深度填 20。只查检索时，关闭「生成答案」，再到右上角「消融开关」确认查询改写、HyDE 和自修正均已关闭。
3. 点击「执行检索」。先点「问题」核对各路预算，再点「图谱召回」查看同一段的图路、融合、送评、整题、最终与上下文位置。画布从左到右展开，窄屏可拖动平移，左下角可缩放或查看全图。

题库包含开发集 20 题和测试集 60 题。反复调试请使用开发集，保留测试集用于配置冻结后的验收。只想看已归档的对照，可以直接打开[图谱证据留存报告](/phases/phase-5-graph-ranking)。

图谱规模可直接在 Neo4j Browser 里查：

```cypher
MATCH (n:Entity) RETURN n.entity_type AS type, count(*) AS count ORDER BY count DESC
```

设计取舍见[知识图谱架构](/architecture/knowledge-graph)，实测结果见[阶段 5](/phases/phase-5)。

## 阶段 7 RAGAS 生成质量评测

RAGAS 需要真实调用裁判模型，每道题约 4~8 次 LLM 调用。先用 2 道题确认
链路与密钥可用，再按 dev / test 划分正式跑：

```bash
# 冒烟：2 道题，确认裁判模型与评分链路可用
uv run python scripts/evaluate.py --split dev --limit 2 --tag smoke

# dev 调优轮次：可反复跑，报告写到 data/eval/reports/phase7/
uv run python scripts/evaluate.py --split dev --tag round0_baseline \
  --change "基线：上下文 5 条、现有 Prompt"

# test 验收：固定配置后只跑一次，结论以这一轮为准
uv run python scripts/evaluate.py --split test --tag final_test

# 只重绘多轮对比表，不重新调用模型
uv run python scripts/evaluate.py --compare round0_baseline round1_context8
```

四项指标与调优记录见[阶段 7](/phases/phase-7)。指标看板 `/metrics` 会自动
读取 `data/eval/reports/phase7/*.json`，不需要改前端。

## 下一步

- 想理解设计取舍：[架构总览](/architecture/overview)
- 想看索引链路：[Indexing Pipeline](/architecture/indexing)
- 想看阶段 1 的验收细节：[阶段 1 · Indexing Pipeline](/phases/phase-1)
- 想看阶段 3 的消融与趋势：[阶段 3 · 检索增强](/phases/phase-3)
- 想读代码：[推荐阅读顺序](/source/reading-path)
