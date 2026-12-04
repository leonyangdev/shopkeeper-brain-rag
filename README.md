# 掌柜智库

面向企业 IT 设备说明书的 RAG 知识库。给定一批 PDF 手册（商用 PC、笔记本、显示器、网关、测量仪器），用自然语言提问，得到**带页码引用**的答案；知识库里没有依据时明确拒答，不编造。

## 当前状态

阶段 0：工程骨架与基础设施。

## 快速开始

```bash
uv sync                                                  # 安装依赖
cp .env.example .env                                     # 配置，填 HF_HOME 与 LLM_API_KEY

# 一行启动全部服务：Milvus + etcd + minio + Attu + VitePress 文档站
docker compose -f docker-compose.infra.yml up -d

uv run python scripts/check_models.py                    # 校验本地模型
uv run pytest -q                                         # 跑测试
```

启动后可直接访问：

| 地址 | 服务 |
|---|---|
| <http://localhost:5173> | 文档站（改 markdown 自动刷新） |
| <http://localhost:8001> | Attu —— Milvus 管理界面 |
| <http://localhost:9001> | MinIO 控制台 |
| <http://localhost:19530> | Milvus（gRPC / REST） |

首次启动 Milvus 要初始化元数据，健康检查报红约 90 秒属正常，`docker compose -f docker-compose.infra.yml ps` 等到 `healthy` 即可。

停止：`docker compose -f docker-compose.infra.yml down`（加 `-v` 连数据卷一起删）。

详细步骤、手动逐项启动与端口冲突排查见[快速启动文档](docs/guide/quick-start.md)，或本地跑起来后看 <http://localhost:5173/guide/quick-start>。

## 文档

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

## 术语

| 术语 | 含义 |
|---|---|
| Indexing Pipeline | 文档 → 解析 → 切片 → 向量化 → 入库（写路径） |
| Retrieval & Generation Pipeline | 提问 → 召回 → 融合 → 精排 → 生成（读路径） |
