# 掌柜智库

面向企业 IT 设备说明书的 RAG 知识库。给定一批 PDF 手册（商用 PC、笔记本、显示器、网关、测量仪器），用自然语言提问，得到**带页码引用**的答案；知识库里没有依据时明确拒答，不编造。

在线文档：<https://leonyangdev.github.io/shopkeeper-brain-rag/>

## 当前状态

**阶段 0 · 工程骨架与基础设施 —— 已完成**（tag `v0`）。

**阶段 1 · Indexing Pipeline —— 已完成。**

已交付：`uv` 工程（Python 3.12 + ruff + pytest）、Milvus 基础设施编排、`core/` 领域模型与 8 个消融开关、Graph 空对象预留、完整索引链路（PyMuPDF + RapidOCR 解析、标题感知切分、BGE-M3 向量化、Milvus 写入）、VitePress 文档站、`Makefile` 与 `.vscode` 一键启动。

阶段 1 实测：45 份 PDF → 38 份合并文档（6 组同内容多型号）→ 1497 个切片；8 份扫描件全部 OCR 成功并缓存；索引 doc_id 与评测集 38/38 对齐；schema 含 30 个字段（`entity_ids` / `sparse_vector` 等预留就位）；型号过滤与软删除过滤验证通过；79 项单元测试 + 4 项 Milvus 集成测试通过；`ruff check` 零告警。

下一步：阶段 2 · Retrieval Pipeline（稠密基线 → 稀疏 → RRF → 精排的单一变量消融）。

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
- [PLAN.md](PLAN.md) —— 九阶段开发规划与验收标准
- [AGENTS.md](AGENTS.md) —— 开发规则总纲（分层、注释、提交、消融开关、评测集）

## 目录

```
src/shopkeeper_brain/
├── core/            领域模型（不依赖业务模块）
├── config/          配置
├── parsing/         文档解析
├── chunking/        切片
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

阶段 1 已实现 `parsing/`、`chunking/`、`embedding/`、`storage/`（Milvus）与 `pipeline/indexing.py`；检索、精排、生成、API 随阶段 2~4 落地。

## 术语

| 术语 | 含义 |
|---|---|
| Indexing Pipeline | 文档 → 解析 → 切片 → 向量化 → 入库（写路径） |
| Retrieval & Generation Pipeline | 提问 → 召回 → 融合 → 精排 → 生成（读路径） |
