# 掌柜智库 RAG 项目开发规划

> 包名：`shopkeeper_brain`　｜　版本：v1.0　｜　制定日期：2026-12-04
> 定位：个人学习 + 企业级完整度 + 简历作品

---

## 0. 文档说明

本规划是项目的**唯一开发依据**。所有阶段严格按序推进，每个阶段必须通过验收标准才能进入下一阶段。

三条贯穿全程的原则：

1. **先跑通再优化** —— 每个阶段结束时系统都是可用状态，不存在「跑不起来」的中间态。
2. **接口先行** —— 能力层先定抽象接口再写实现，下游只依赖接口，为后续扩展留出接缝。
3. **不为用而用** —— 任何技术引入必须能回答「不用它会怎样」，答不上来就不引入（见 §13 不做清单）。

**命名约定**：全项目**禁止使用自造缩写**作为目录名或模块名。
- ✅ `knowledge_graph/`、`reciprocal_rank_fusion.py`、`hypothetical_document.py`
- ❌ `kg/`、`rrf.py`、`hyde.py`
- 例外：业界通用标准术语保持原样（`api/`、`core/`、`utils/`、`BM25`、`BGE`、`LLM`）

**术语约定**：

| 术语 | 含义 |
|---|---|
| **Indexing Pipeline**（索引流水线） | 文档 → 解析 → 切片 → 向量化 → 入库的写入链路 |
| **Retrieval & Generation Pipeline**（检索生成流水线） | 提问 → 召回 → 融合 → 精排 → 生成的读取链路 |

---

## 1. 项目目标与定位

### 1.1 业务场景

**企业 IT 设备售后场景**：客服与技术支持人员面对大量设备说明书（商用 PC、笔记本、显示器、网关、测量仪器），需要用自然语言快速获得**带引用依据**的答案。

典型问题：
- 「G540 怎么加装内存条？」
- 「UT196 测量直流电压时量程怎么选？」
- 「设备开机显示 Err-1 是什么意思？」
- 「保险丝烧了要换什么规格？」
- 「B3-241H 显示器支持哪些视频接口？」

这类提问有三个特征让传统搜索失效：表述高度语义化、答案分散在图表中、大量文档为扫描图片型 PDF —— 全文检索根本无从建立。这是 RAG 要解决的核心痛点。

### 1.2 项目目标

| 维度 | 目标 |
|---|---|
| 学习 | 吃透 RAG 全链路每个环节的原理与权衡，能独立讲清 |
| 工程 | 分层清晰、面向对象、可测试、可容器化一键启动 |
| 效果 | 答案必须可溯源到原文位置；无依据时必须拒答，不允许幻觉 |
| 可观测 | **从最简 RAG 到 Graph RAG、Agentic RAG，每一步改动都有指标可证** |
| 简历 | 覆盖多路召回、RRF、精排、HyDE、知识图谱、LangGraph、RAGAS 全部主流技术点 |

### 1.3 语料现状

`original-docs/`：**45 份 PDF，790 页，42.3 万字符。**

领域分布：

| 品类 | 份数 | 代表型号 |
|---|---|---|
| 华为擎云商用 PC / 笔记本 | 19 | G540 / G740 / L420x / L540 / L540x / M272Q / S520 Gen2 / S540 / W515y / W525 / W585y / B530 / B730 / L410 / L420 / W515 / W515X / W585 / W585X |
| HUAWEI MateBook / MateStation | 5 | B5-440 / B7-420 / B515 / B520 / MateStation S |
| 华为显示器 | 4 | B3-211H / B3-241H / B3-242H / B3-243H |
| 网关 / 网桥 | 3 | Aolynk CB304n / H3C LA2608 / 迅饶网关 |
| 测量仪器 | 14 | hak180 / UT71ABCDE / UT58E / UT56 / UT196 / UT120C / UT89XE 等 |

篇幅分布：单份 1~60 页，字符 0~24327。最长为 `hak180使用说明书.pdf`（60 页 / 24327 字符）。

#### 1.3.1 8 份扫描件需要 OCR

优利德 UT 系列的 8 份 PDF 没有文字层，`pymupdf` 提取返回空或极少字符：

| 文档 | 页数 | 可提取字符 |
|---|---|---|
| UT105+ / UT107+ 中文说明书 | 21 | 0 |
| UT120C 中文说明书 | 28 | 0 |
| UT122 使用说明书 | 2 | 0 |
| UT89XE 说明书 | 2 | 0 |
| UT89XE 英文说明书 | 2 | 0 |
| UT196 专业万用表说明书 | 15 | 37 |
| UT33+ 系列中文说明书 | 2 | 43 |
| UT39E+ 中文说明书 | 3 | 27 |

**索引流水线必须内置 OCR 能力**，否则这部分语料无法入库。方案见 §7 阶段 1。

#### 1.3.2 6 组内容完全相同的文档

| 重复组 | 字符 | 涉及型号 |
|---|---|---|
| 3 份 | 10135 | 华为擎云 G540 / S520 Gen2 / S540 |
| 2 份 | 15918 | 华为擎云 L540 / L420 |
| 2 份 | 15680 | 华为擎云 W515y / W585y |
| 2 份 | 15720 | 华为擎云 W515X / W585X |
| 2 份 | 8050 | 华为擎云 B530 / B730 |
| 2 份 | 9299 | 华为显示器 B3-241H / B3-242H |

这是「同一模具换型号名」的典型情况，在企业文档场景极其常见。它带来三个必须正面处理的设计问题：

1. **去重时不能丢掉型号信息** —— 用户问「G540 怎么装内存」，但文档标题是 G540/S520/S540 共用的。若去重只留一份且丢掉其余型号，这些问题就检索不到了
2. **检索结果会高度同质** —— 相似文档产生近乎相同的 chunk，召回冗余、答案易混淆
3. **必须靠稀疏检索精确区分型号** —— 这是 `exact_code` 维度的核心价值所在

→ 解决方案见 §3.6 Metadata 设计（`product_models` 数组 + 型号过滤）。

#### 1.3.3 去重必须基于文件字节哈希

5 份扫描件（UT105+/UT107+、UT120C、UT122、UT89XE ×2）提取出的文本都是空字符串，**文本哈希完全相同**。若用「提取文本的哈希」做去重，这 5 份不同文档会被误判为重复。

因此去重必须基于 **PDF 文件字节哈希**（`file_hash`），OCR 完成后再计算内容哈希用于增量检测。详见 §3.6.2。

---

## 2. 技术栈与版本基线

> 版本于 2026-12-04 从 PyPI / npm / Docker Hub 实测查询。执行 `uv add` / `npm i` 时以实际解析结果为准，遇到破坏性变更按 §14 风险回退方案处理。

### 2.1 后端（Python 3.12 + uv）

| 组件 | 包 | 版本 | 用途 |
|---|---|---|---|
| 编排框架 | `langgraph` | 1.2.25 | 阶段 6 引入，用于带环的 Agentic 工作流 |
| LLM 基础类型 | `langchain-core` | 1.9.0 | Message / Runnable 基础类型 |
| 向量库客户端 | `pymilvus` | 3.0.4 | Milvus 直连，稠密 + 稀疏向量 |
| Web 框架 | `fastapi` | 0.165.1 | API 服务 + Swagger |
| ASGI 服务器 | `uvicorn` | 0.55.0 | |
| 数据校验 | `pydantic` | 2.14.4 | 领域模型、API schema |
| 配置管理 | `pydantic-settings` | 2.16.4 | `.env` → Settings 单例 |
| LLM 网关 | `litellm` | 1.112.1 | 统一封装云 API，支持多厂商切换 |
| Embedding | `FlagEmbedding` | 1.4.2 | 加载本地 BGE-M3（**同时输出稠密 + 稀疏**） |
| 深度学习运行时 | `torch` | latest | 本地推理（MPS / CPU） |
| PDF 文本层提取 | `pymupdf` | 2.2 | 有文字层的 PDF 直接提取（快、准） |
| PDF OCR 解析 | `mineru` | 4.3.0 | 扫描件 → Markdown，含表格识别 |
| OCR 备选 | `rapidocr-onnxruntime` | latest | MinerU 装不上时的回退，纯 CPU |
| 图数据库客户端 | `neo4j` | 6.4.1 | 阶段 5 引入 |
| 评测 | `ragas` | 0.4.4 | 阶段 7 引入 |
| 文件上传 | `python-multipart` | 0.0.34 | |
| HTTP 客户端 | `httpx` | 0.29.0 | |
| 测试 | `pytest` | 9.2.0 | |
| Lint / Format | `ruff` | 0.17.6 | |
| 包管理 | `uv` | latest | 锁定 `uv.lock` |

**刻意不引入**：`langchain-community`、`langchain-milvus`、`sentence-transformers`（理由见 §3.5）。

### 2.2 本地模型（已下载，直接使用）

| 模型 | 路径 | 用途 | 关键特性 |
|---|---|---|---|
| `BAAI/bge-m3` | `~/.cache/huggingface/hub/models--BAAI--bge-m3` | Embedding | **一次前向同时输出稠密(1024) + 稀疏(250002) 向量** |
| `BAAI/bge-reranker-v2-m3` | `~/.cache/huggingface/hub/models--BAAI--bge-reranker-v2-m3` | 精排 | cross-encoder，多语言 |

**BGE-M3 是本项目架构简化的关键**：

```
                    ┌─ 稠密向量 1024 维      → 语义召回
BAAI/bge-m3 ────────┤
                    └─ 稀疏向量 250002 维    → 关键词/型号/故障码精确召回
                       （lexical weights，学习式稀疏）
```

- 一个模型同时解决两路召回，**不需要 Milvus BM25**，架构少一个组件
- 学习式稀疏（SPLADE 风格）在中文上的表现优于传统 BM25
- 本地权重完整：已验证 `sparse_linear.pt`、`colbert_linear.pt`、`pytorch_model.bin` 均在
- colbert 多向量模式**暂不使用**（存储与检索成本高，收益待验证）

**配置要点**：

```ini
EMBEDDING_MODEL=BAAI/bge-m3
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
HF_HUB_OFFLINE=1          # 强制走本地缓存，禁止联网下载
HF_HOME=/Users/longyang/.cache/huggingface
EMBEDDING_DEVICE=auto     # mps / cuda / cpu 自动选择
EMBEDDING_BATCH_SIZE=8
```

> `HF_HUB_OFFLINE=1` 很重要：否则首次加载时 `transformers` 会尝试联网校验，既慢又可能失败。
> 容器化时需把 `~/.cache/huggingface` 挂载进 backend 容器（见 §10.2）。

### 2.3 前端（React 技术栈）

| 组件 | 包 | 版本 |
|---|---|---|
| 框架 | `next` | 16.5.0 |
| UI 库 | `react` / `react-dom` | 19.3.1 |
| AI SDK 核心 | `ai` | 7.1.0 |
| AI SDK React 绑定 | `@ai-sdk/react` | 4.0.195 |
| AI Elements | `ai-elements` | 1.9.1（CLI 安装，组件复制进项目） |
| 组件基座 | `shadcn`（CLI） | 4.24.0 |
| 样式 | `tailwindcss` | 4.3.5 |
| 工具库 | `class-variance-authority` / `clsx` / `tailwind-merge` | 0.7.1 / 2.1.1 / 3.7.3 |
| 图标 | `lucide-react` | 1.87.0 |
| 类型 | `typescript` | 7.0.2 |
| 类型定义 | `@types/react` | 19.3.3 |
| Lint | `eslint` / `eslint-config-next` | 10.16.0 / 16.5.0 |

**AI Elements 说明**：基于 shadcn/ui 的组件库 + 自定义 registry，通过 `npx ai-elements@latest` 安装，**把组件源码复制进项目**（无运行时依赖），可自由修改。用到的核心组件：`Conversation`、`Message`、`PromptInput`、`Response`、`Sources`、`Reasoning`、`Suggestion`、`Loader`。

`Sources` 组件正好用来展示引用依据 —— 这是本项目的核心需求。

### 2.4 基础设施（Docker 镜像）

| 组件 | 镜像 | 说明 |
|---|---|---|
| 向量数据库 | `milvusdb/milvus:v3.0.7` | 支持 arm64；依赖 etcd `v3.5.25` + minio |
| 图数据库 | `neo4j:5.26.34-community` | 阶段 5 引入 |
| 反向代理 | `nginx:1.30.8-alpine` | 前端 + API 反代 + 文档站 |

> **Milvus 编排不要自己拼版本**。基于官方 `deployments/docker/standalone/docker-compose.yml` 改造，它已锁定匹配的 etcd / minio 版本。

### 2.5 文档站

| 组件 | 版本 |
|---|---|
| VitePress | 1.6.4 |

> VitePress 自带 Vite 依赖，**不要**在 `docs/` 下单独安装 Vite。

### 2.6 版本锁定策略

- 后端：`pyproject.toml` 写 `>=x.y,<x+1`，`uv.lock` 精确锁定，提交入库
- 前端：`package.json` 精确版本（去掉 `^`），`package-lock.json` 提交入库
- 镜像：compose 文件里全部用**具体 tag**，禁止 `latest`

---

## 3. 总体架构

### 3.1 分层模型

```
┌──────────────────────────────────────────────────────────┐
│  接入层  api/           FastAPI 路由 · Schema · 依赖注入     │
│                        stream/  AI SDK 协议适配            │
├──────────────────────────────────────────────────────────┤
│  编排层  pipeline/      IndexingPipeline · RAGPipeline     │
│          orchestration/ LangGraph（阶段 6）                │
├──────────────────────────────────────────────────────────┤
│  能力层  parsing · chunking · embedding · storage          │
│          retrieval · rerank · query · generation           │
│          knowledge_graph                                   │
├──────────────────────────────────────────────────────────┤
│  领域层  core/          Document · Chunk · RetrievedChunk   │
│                         Answer · 枚举 · 值对象              │
├──────────────────────────────────────────────────────────┤
│  基础层  config/ · utils/                                  │
└──────────────────────────────────────────────────────────┘
```

**依赖铁律**：只允许上层依赖下层，禁止反向依赖。`core/` 不 import 任何业务模块；能力层之间禁止横向 import（只能通过编排层串联）。

### 3.2 两条流水线

**Indexing Pipeline**（索引流水线，写路径）

```
PDF → 解析(Parser) → 切片(Chunker) → 向量化(Embedder: 稠密+稀疏)
                                          │
                                          ├→ 入库(VectorStore)
                                          └→ 实体抽取 → 图谱(GraphStore)  [阶段 5]
```

**Retrieval & Generation Pipeline**（检索生成流水线，读路径）

```
提问 → 查询改写(Rewriter) → 多路召回(Retriever × N)
     → 融合(Fusion) → 精排(Reranker) → 生成(Generator) → 答案 + 引用
                                    └→ 图谱增强(GraphAugmenter)  [阶段 5]
                                    └→ 自修正回环  [阶段 6]
```

### 3.3 目录结构

```
rag/
├── pyproject.toml
├── uv.lock
├── .python-version                     # 3.12
├── .env.example
├── .gitignore
├── Makefile
├── README.md
├── PLAN.md                             # 本文件
│
├── .vscode/                            # 一键运行配置
│   ├── tasks.json                      # 24 个任务，含「一键启动全栈」
│   ├── launch.json                     # 9 个调试配置 + 1 个复合配置
│   ├── settings.json
│   └── extensions.json
│
├── docker-compose.yml                  # 全栈（演示 / 部署）
├── docker-compose.infra.yml            # 仅基础设施（本地开发）
│
├── deploy/
│   ├── backend.Dockerfile
│   ├── frontend.Dockerfile
│   ├── docs.Dockerfile
│   ├── nginx/
│   │   ├── app.conf
│   │   └── docs.conf
│   └── milvus/                         # 官方 standalone 编排改造
│
├── docs/                               # VitePress 文档站
│   ├── .vitepress/config.mts
│   ├── index.md
│   ├── guide/                          # 快速启动
│   ├── architecture/                   # 架构说明
│   ├── source/                         # 源码阅读指引
│   └── phases/                         # 各阶段实现笔记
│
├── data/
│   ├── raw/                            # 原始 PDF
│   ├── parsed/                         # 解析产物（Markdown，OCR 结果缓存）
│   └── eval/                           # 评测集与报告（git 版本化）
│       ├── retrieval_set.jsonl
│       ├── generation_set.jsonl
│       └── reports/
│
├── src/shopkeeper_brain/
│   ├── core/                           # 领域模型（无业务依赖）
│   │   ├── document.py                 # Document / ParsedDocument
│   │   ├── chunk.py                    # Chunk / ChunkMetadata
│   │   ├── retrieval.py                # RetrievedChunk / RecallSource / GraphPath
│   │   ├── answer.py                   # Answer / Citation
│   │   ├── ablation.py                 # AblationConfig（消融开关）
│   │   └── enums.py
│   │
│   ├── config/
│   │   ├── settings.py                 # pydantic-settings 单例
│   │   └── constants.py
│   │
│   ├── parsing/                        # 解析
│   │   ├── base.py                     # BaseParser(ABC)
│   │   ├── text_layer_detector.py      # 判断 PDF 是否有文字层
│   │   ├── pymupdf_parser.py           # 文字层提取
│   │   ├── mineru_parser.py            # OCR + 表格识别
│   │   ├── rapidocr_parser.py          # OCR 回退方案
│   │   ├── markdown_parser.py
│   │   └── factory.py                  # ParserRegistry
│   │
│   ├── chunking/                       # 切片
│   │   ├── base.py                     # BaseChunker(ABC)
│   │   ├── recursive.py
│   │   ├── markdown_header.py          # 标题层级感知
│   │   ├── semantic.py                 # 语义切分（阶段 5）
│   │   ├── small_to_big.py             # 父子块
│   │   └── factory.py
│   │
│   ├── embedding/
│   │   ├── base.py                     # BaseEmbedder(ABC)
│   │   ├── bge_m3_embedder.py          # 稠密 + 稀疏一次输出
│   │   └── factory.py
│   │
│   ├── storage/
│   │   ├── base.py                     # BaseVectorStore(ABC)
│   │   ├── milvus_store.py
│   │   ├── graph_base.py               # BaseGraphStore(ABC)      ← 预留
│   │   ├── null_graph_store.py         # NullGraphStore           ← 预留
│   │   ├── neo4j_store.py              # 阶段 5
│   │   └── factory.py
│   │
│   ├── retrieval/                      # 召回与融合
│   │   ├── base.py                     # BaseRetriever(ABC)
│   │   ├── dense.py
│   │   ├── sparse.py
│   │   ├── graph_retriever.py          # 阶段 5
│   │   ├── registry.py                 # RetrieverRegistry（N 路并行）
│   │   └── fusion/
│   │       ├── base.py                 # BaseFusion(ABC)
│   │       ├── reciprocal_rank_fusion.py
│   │       └── weighted.py
│   │
│   ├── rerank/
│   │   ├── base.py                     # BaseReranker(ABC)
│   │   ├── bge_reranker.py
│   │   ├── noop.py                     # NoopReranker（开关关闭时透传）
│   │   └── factory.py
│   │
│   ├── query/                          # 查询理解
│   │   ├── base.py                     # BaseQueryRewriter(ABC)
│   │   ├── llm_rewriter.py             # 型号消歧改写
│   │   ├── hypothetical_document.py    # 假设性文档生成
│   │   └── factory.py
│   │
│   ├── knowledge_graph/                # 知识图谱（阶段 5）
│   │   ├── base.py                     # BaseEntityExtractor(ABC) ← 预留
│   │   ├── null_extractor.py           # NullEntityExtractor      ← 预留
│   │   ├── llm_extractor.py
│   │   ├── schema.py                   # 实体/关系类型定义
│   │   └── augmenter.py                # GraphAugmenter
│   │
│   ├── generation/
│   │   ├── base.py                     # BaseLLM(ABC)
│   │   ├── litellm_client.py
│   │   ├── prompts.py                  # Prompt 模板集中管理
│   │   ├── generator.py                # AnswerGenerator（引用 + 拒答）
│   │   └── citation.py                 # CitationBuilder
│   │
│   ├── pipeline/                       # 编排（直线版）
│   │   ├── indexing.py                 # IndexingPipeline
│   │   └── rag.py                      # RAGPipeline
│   │
│   ├── orchestration/                  # LangGraph（阶段 6）
│   │   ├── state.py                    # RAGState
│   │   ├── nodes/
│   │   ├── edges.py                    # 条件路由
│   │   └── builder.py
│   │
│   ├── evaluation/
│   │   ├── dataset.py                  # 评测集加载与校验
│   │   ├── retrieval_metrics.py        # Recall@k / MRR / HitRate（零 LLM）
│   │   ├── ragas_runner.py             # 阶段 7
│   │   └── report.py                   # 报告 + 配置快照
│   │
│   ├── api/
│   │   ├── app.py                      # create_app()
│   │   ├── deps.py                     # 依赖注入（单例）
│   │   ├── errors.py                   # 统一错误处理
│   │   ├── schemas/                    # 请求/响应模型
│   │   ├── routers/
│   │   │   ├── health.py
│   │   │   ├── documents.py
│   │   │   ├── chat.py
│   │   │   ├── retrieve.py
│   │   │   └── evaluation.py
│   │   └── stream/                     # AI SDK 协议适配（见 §9.3）
│   │       ├── protocol.py             # 协议帧编码
│   │       └── adapter.py              # Answer 事件 → 协议帧
│   │
│   └── utils/
│       ├── logging.py                  # 结构化日志 + trace_id
│       ├── text.py
│       └── hashing.py                  # file_hash / content_hash
│
├── frontend/                           # Next.js App Router
│   ├── package.json
│   ├── next.config.ts
│   ├── tsconfig.json
│   ├── components.json                 # shadcn/ui 配置
│   └── src/
│       ├── app/
│       │   ├── layout.tsx
│       │   ├── page.tsx                # 对话页
│       │   ├── documents/page.tsx
│       │   ├── debug/page.tsx
│       │   └── evaluation/page.tsx
│       ├── components/
│       │   ├── ui/                     # shadcn/ui 基础组件
│       │   ├── ai-elements/            # AI Elements 组件（复制进项目）
│       │   └── chat/                   # 项目自定义组件
│       ├── lib/
│       │   ├── api.ts                  # 后端 API 客户端
│       │   └── utils.ts
│       ├── hooks/
│       └── types/
│
├── scripts/
│   ├── check_models.py                 # 校验本地模型可用性
│   ├── ingest.py                       # 索引入口
│   ├── query.py                        # 命令行问答
│   ├── eval_retrieval.py               # 检索指标（零 LLM）
│   └── evaluate.py                     # RAGAS 全指标
│
└── tests/
    ├── unit/
    ├── integration/
    └── conftest.py
```

### 3.4 面向对象设计约定

每个能力模块统一采用三段式：

```
base.py      抽象基类（ABC），定义契约
xxx.py       具体实现，只关心自己的算法
factory.py   注册表 + 工厂，按配置产出实例
```

具体约定：

1. **面向接口编程**：编排层（`pipeline/`、`api/`）只 import `base.py` 中的 ABC，**禁止**直接 import 具体实现类。实现切换只改配置。
2. **依赖注入**：`api/deps.py` 用 FastAPI `Depends` 提供进程级单例（Embedder、VectorStore、RAGPipeline），避免每请求重复加载模型。
3. **单一职责**：一个类只做一件事。`RAGPipeline` 只负责编排，不写具体算法；算法全在能力层。
4. **值对象不可变**：领域模型用 `@dataclass(frozen=True)`，避免状态被意外篡改（对后续 LangGraph 状态设计尤其重要）。
5. **配置驱动**：`settings.py` 集中所有开关，代码里不出现硬编码路径、模型名、阈值。

### 3.5 为什么不依赖 LangChain 的 Retriever / VectorStore 体系

- 我们需要在 `ChunkMetadata` 里塞预留字段（`entity_ids` 等），自研模型更贴合
- LangChain 的 `Document` 抽象会屏蔽 Milvus schema 细节，而 schema 预留恰恰是本项目的关键设计点
- 少一层封装，代码更短、原理更透明，适合学习
- 避免 LangChain 抽象泄漏导致调试困难

保留使用 LangChain 生态的部分：`langchain-core`（Message / Runnable 基础类型）、阶段 6 的 `langgraph`。

`FlagEmbedding` 而非 `sentence-transformers`：`BGEM3FlagModel` 能一次前向输出稠密 + 稀疏向量，`sentence-transformers` 只能拿稠密向量，会让我们多加载一个模型。

### 3.6 Metadata 元数据设计（企业级预留）

> **设计原则**：Metadata 是 RAG 系统的骨架。**Milvus 新增字段必须重建 collection**，所以字段必须一次建齐；不确定是否需要的字段，宁可先建成 JSON 扩展字段，也不要等以后改 schema。

#### 3.6.1 三层元数据模型

```
DocumentMetadata（一份 PDF 一条，存关系库 / Milvus 标量字段）
    │  身份 · 溯源 · 业务 · 版本 · 权限 · 生命周期 · 质检
    ↓ 继承
ChunkMetadata（一个 chunk 一条，存 Milvus 标量字段）
    │  结构 · 父子 · 语义 · 权限 · 生命周期
    ↓
RetrievedChunk（运行时，带召回来源与图谱路径）
```

#### 3.6.2 DocumentMetadata 字段设计

| 分组 | 字段 | 类型 | 阶段 1 | 企业级用途 |
|---|---|---|---|---|
| **身份** | `doc_id` | UUID | 填充 | 主键 |
| | `file_hash` | str(64) | 填充 | **PDF 字节哈希，去重依据**（见 §1.3.3） |
| | `content_hash` | str(64) | 填充 | **解析后文本哈希**，用于增量更新检测 |
| **溯源** | `file_names` | `list[str]` | 填充 | **一份内容对应多个文件名**（重复组合并后保留全部） |
| | `file_size` | int | 填充 | |
| | `mime_type` | str | 填充 | |
| | `source_uri` | str | 预留 | 原始存储位置（S3 / 内部系统），支持重新抓取 |
| **业务** | `brand` | str | 填充 | 华为 / H3C / Aolynk / 优利德 / hak180 |
| | `product_line` | str | 填充 | 擎云 / MateBook / MateStation / 显示器 / 网关 / 仪器 |
| | **`product_models`** | **`list[str]`** | **填充** | **一份文档对应多个型号**（见 §3.6.3） |
| | `category` | str | 填充 | pc / monitor / gateway / instrument |
| | `doc_type` | str | 填充 | user_manual / safety_manual / config_guide |
| | `language` | str | 填充 | zh-cn / en |
| | `region` | str | 预留 | 地区版本差异 |
| **版本** | `doc_version` | str | 填充 | 从文件名提取，如 `Windows11_03`、`KOS_05` |
| | `effective_date` | datetime | 预留 | **时效性过滤**：旧版文档不该被召回 |
| | `supersedes` | UUID | 预留 | 版本链，支持「只召回最新版」 |
| **权限** | `tenant_id` | str | 预留 | **多租户隔离**，检索强制 filter |
| | `visibility` | str | 预留 | public / internal / confidential |
| | `allowed_roles` | `list[str]` | 预留 | RBAC 角色级过滤 |
| **生命周期** | `status` | str | 填充 | active / deprecated / archived |
| | `created_at` / `updated_at` | datetime | 填充 | 增量更新检测 |
| | `ingested_at` | datetime | 填充 | 审计 |
| | `deleted_at` | datetime | 预留 | **软删除**，保留溯源与可恢复 |
| **质检** | `parse_status` | str | 填充 | success / partial / failed |
| | `parse_method` | str | 填充 | pymupdf / mineru / rapidocr |
| | `page_count` / `char_count` | int | 填充 | |
| | `quality_score` | float | 预留 | 解析质量评分，低分文档告警 |
| **扩展** | `extra` | JSON | 预留 | **未预期字段兜底，避免改 schema** |

#### 3.6.3 核心难点：一份内容对应多个型号

语料中 6 组文档内容完全相同但型号不同。处理策略：

```
华为擎云 G540 用户指南.pdf  ┐
华为擎云 S520 Gen2 用户指南.pdf ├─ file_hash 不同但 content_hash 相同 ─→ 合并为 1 条 Document
华为擎云 S540 用户指南.pdf  ┘                          file_names     = [3 个文件名]
                                                          product_models = ["G540","S520 Gen2","S540"]
```

**为什么必须保留全部型号**：用户问「G540 怎么装内存」时，若只保留一份且丢掉 G540 型号，这条问题就检索不到了。

**检索时的型号匹配**：把 `product_models` 建成 Milvus `ARRAY<VARCHAR>` 字段并建倒排索引，支持：
- `product_models[0] == "G540"` 精确过滤
- 或把型号作为查询改写的一部分注入 query（`llm_rewriter` 负责）

**这带来一个额外的评测价值**：`exact_code` 维度能真正检验「能否在同质文档中精确区分型号」—— 这是稀疏检索的核心价值所在。

#### 3.6.4 ChunkMetadata 字段设计

| 分组 | 字段 | 类型 | 阶段 1 | 用途 |
|---|---|---|---|---|
| **身份** | `chunk_id` | str(64) | 填充 | 主键，格式 `{doc_id}_c{index:04d}` |
| | `doc_id` | UUID | 填充 | 外键，关联文档 |
| | `chunk_index` | int | 填充 | 块在文档内的序号 |
| **结构** | `page_no` | int | 填充 | 引用溯源 |
| | `page_range` | `list[int]` | 预留 | 跨页 chunk |
| | `heading_path` | str(512) | 填充 | 标题层级，如 `第3章 > 3.2 硬件安装 > 内存` |
| | `section_type` | str | 预留 | body / table / figure_caption / warning |
| | `char_count` / `token_count` | int | 填充 | 长度统计 |
| **父子** | `parent_chunk_id` | str(64) | 预留 | Small-to-Big 检索用 |
| | `chunk_level` | str | 预留 | small / big |
| **语义** | `summary` | str(512) | 预留 | 块摘要，提升召回质量 |
| | `keywords` | `list[str]` | 预留 | 关键词加权 |
| | **`entity_ids`** | `list[str]` | **预留写 `[]`** | **阶段 5 图谱过滤** |
| **权限** | `tenant_id` | str | 预留 | **从文档继承**，检索强制 filter |
| **生命周期** | `is_active` | bool | 填充 | **软删除标记**，检索默认过滤 |
| | `created_at` | datetime | 填充 | |
| **扩展** | `extra` | JSON | 预留 | 兜底字段 |

#### 3.6.5 企业级扩展预留点

| 能力 | 预留方式 | 阶段 1 状态 | 启用成本 |
|---|---|---|---|
| **多租户隔离** | `tenant_id` 贯穿 doc/chunk，检索强制 filter | 字段存在，恒为 `default` | 改配置 + 加 filter，无重构 |
| **RBAC 权限** | `allowed_roles` 数组 + 检索时 filter | 字段存在，恒为空 | 加鉴权中间件 + filter |
| **文档版本管理** | `supersedes` + `effective_date` | 字段存在，恒为 null | 加「只召回最新版」逻辑 |
| **时效性过滤** | `effective_date` 区间过滤 | 字段存在 | 加 filter 条件 |
| **软删除与恢复** | `is_active` + `deleted_at` | `is_active` 已生效 | 已有 |
| **增量更新** | `file_hash` + `content_hash` + `updated_at` | 已生效 | 已有 |
| **审计追溯** | `ingested_at` + `created_by` + `trace_id` | 部分生效 | 补字段值 |
| **分区加速** | `tenant_id` / `product_line` 作 Milvus partition key | 字段存在 | 改建表参数（**需重建 collection**，故提前规划） |
| **混合结构化检索** | 标量字段 filter 与向量检索组合 | 字段齐备 | 写 filter 表达式 |

#### 3.6.6 硬性约束

1. **Milvus 字段必须一次建齐** —— 加字段要重建 collection 并重新灌数据，代价极高。宁可多建 JSON `extra` 字段，也不要以后改 schema。
2. **去重必须基于 `file_hash`（PDF 字节哈希）** —— 5 份扫描件提取文本都是空字符串，文本哈希相同会被误判为重复。
3. **`product_models` 必须是数组** —— 单值字段无法表达「一份文档多型号」。
4. **权限字段从第一天就建** —— 企业级项目后期补权限过滤，往往要重写整条检索链路。
5. **`tenant_id` 必须有索引** —— 多租户场景下每个查询都要带 filter，无索引会全表扫描。
6. **软删除优先于物理删除** —— 保留溯源能力，支持误删恢复与审计。

#### 3.6.7 阶段 1 验收

- [ ] Milvus schema 包含 §3.6.4 全部字段（含预留字段与 `extra` JSON）
- [ ] 6 组重复文档合并为 6 条 Document，`product_models` 与 `file_names` 保留全部型号/文件名
- [ ] 5 份空文本扫描件**未被误判为重复**（各为独立 Document）
- [ ] 用 `product_models` 过滤查询能分别命中 G540 / S520 Gen2 / S540
- [ ] `tenant_id` 字段存在且有索引
- [ ] `is_active` 过滤生效（软删除的 chunk 不会被召回）
- [ ] 抽取 5 个 chunk 核对：`heading_path` 格式正确、`page_no` 准确

---

## 4. Graph 能力设计预留

> **要求**：提前完成 Graph 相关能力的设计预留与接入准备，避免后续重构。
>
> **核心思路**：用「抽象接口 + 空对象实现（Null Object）+ 预留字段」三件套，让阶段 1 的代码在阶段 5 接入 Neo4j 时**不需要修改任何已有业务代码**，只需新增实现类并在工厂注册。

### 4.1 预留清单

| # | 预留点 | 落地阶段 | 阶段 1 状态 | 阶段 5 动作 |
|---|---|---|---|---|
| 1 | `RecallSource` 枚举含 `GRAPH` | 0 | 已定义，未使用 | 图谱召回结果标记 |
| 2 | `RetrievedChunk.graph_paths` 字段 | 0 | 存在，默认 `None` | 填充关系链 |
| 3 | `ChunkMetadata.entity_ids` 字段 | 0 | 存在，建库写 `[]` | 写入抽取结果 |
| 4 | Milvus schema 预留 `entity_ids` | 1 | 建表时即包含 | 填充 + 过滤查询 |
| 5 | `BaseGraphStore` 抽象类 | 0 | 接口已定义 | — |
| 6 | `NullGraphStore` 空实现 | 0 | 注册为默认实现 | 替换为 `Neo4jGraphStore` |
| 7 | `BaseEntityExtractor` 抽象类 | 0 | 接口已定义 | — |
| 8 | `NullEntityExtractor` 空实现 | 0 | 注册为默认实现 | 替换为 `LLMEntityExtractor` |
| 9 | `BaseRetriever` + `RetrieverRegistry` | 1 | 支持 N 路并行，启用 1 路 | 注册第 3 路 |
| 10 | `BaseFusion` 支持任意路数 + 每路权重 | 1 | 实现 RRF，路数可配 | 调图谱权重 |
| 11 | `GraphAugmenter` 接口 + 空实现 | 2 | 已接线，no-op | 实现图谱上下文增强 |
| 12 | `RAGState.graph_context` 字段 | 0 | 存在，默认 `[]` | 填充三元组 |
| 13 | `Settings` 中 `neo4j_*` / `graph_*` 配置 | 0 | 存在，默认关闭 | 打开开关 |

### 4.2 关键接口定义

**领域模型（`core/retrieval.py`）**

```python
class RecallSource(str, Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    GRAPH = "graph"          # 阶段 5 使用，阶段 1 就定义好


@dataclass(frozen=True)
class GraphPath:
    """图谱召回附带的关系链，用于答案可解释性"""
    nodes: tuple[str, ...]        # 实体 ID 序列
    relations: tuple[str, ...]    # 关系类型序列
    confidence: float


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float
    source: RecallSource
    metadata: ChunkMetadata
    graph_paths: tuple[GraphPath, ...] | None = None   # 预留
```

**图谱存储接口（`storage/graph_base.py`）**

```python
class BaseGraphStore(ABC):
    @abstractmethod
    def upsert_entities(self, entities: list[Entity]) -> None: ...

    @abstractmethod
    def upsert_relations(self, relations: list[Relation]) -> None: ...

    @abstractmethod
    def query_neighbors(
        self, entity_ids: list[str], hops: int = 1, limit: int = 50
    ) -> list[GraphPath]: ...

    @abstractmethod
    def health_check(self) -> bool: ...
```

**空对象实现（`storage/null_graph_store.py`）**

```python
class NullGraphStore(BaseGraphStore):
    """阶段 1-4 的默认实现。所有方法安全返回空，
    让业务代码无需任何 if 判断即可运行。"""

    def upsert_entities(self, entities): return None
    def upsert_relations(self, relations): return None
    def query_neighbors(self, entity_ids, hops=1, limit=50): return []
    def health_check(self): return True
```

**实体抽取接口（`knowledge_graph/base.py`）**

```python
class BaseEntityExtractor(ABC):
    @abstractmethod
    def extract(self, chunk: Chunk) -> ExtractionResult: ...
    # ExtractionResult.entities / .relations / .entity_ids
```

### 4.3 多路召回的预留

`RetrieverRegistry` 从第一天起就按「N 路并行」设计，阶段 2 只是把启用列表长度设为 1：

```python
class RetrieverRegistry:
    def __init__(self, retrievers: dict[RecallSource, BaseRetriever]):
        self._retrievers = retrievers

    async def retrieve_all(
        self, query: str, sources: list[RecallSource], top_k: int
    ) -> dict[RecallSource, list[RetrievedChunk]]:
        # asyncio.gather 并行执行，单路时退化为顺序
        ...
```

`ReciprocalRankFusion` 接受任意路数的输入，并为每一路配置独立权重：

```python
class ReciprocalRankFusion(BaseFusion):
    def __init__(self, k: int = 60, weights: dict[RecallSource, float] | None = None):
        self._k = k
        self._weights = weights or {
            RecallSource.DENSE: 1.0,
            RecallSource.SPARSE: 1.0,
            RecallSource.GRAPH: 1.0,     # 阶段 5 调优
        }

    def fuse(self, results: dict[RecallSource, list[RetrievedChunk]], top_k: int):
        # 某一路为空时自动跳过，不报错
        ...
```

### 4.4 Milvus Schema 预留

**Milvus 新增字段需要重建 collection**，所以阶段 1 建表时就把字段留齐（完整字段见 §3.6.4）：

| 字段 | 类型 | 阶段 1 | 阶段 3 | 阶段 5 |
|---|---|---|---|---|
| `dense_vector` | FLOAT_VECTOR(1024) | 填充 | — | — |
| `sparse_vector` | SPARSE_FLOAT_VECTOR(250002) | **预留建字段** | 填充 | — |
| `parent_chunk_id` | VARCHAR(64) | 预留 | — | — |
| **`entity_ids`** | **ARRAY\<VARCHAR\>** | **预留，写 `[]`** | — | **填充，用于图谱过滤** |

### 4.5 配置预留

`settings.py` 中从阶段 0 就包含以下配置项（默认关闭）：

```python
# 知识图谱（阶段 5 启用）
neo4j_enabled: bool = False
neo4j_uri: str = "bolt://localhost:7687"
neo4j_user: str = "neo4j"
neo4j_password: str = ""
graph_recall_enabled: bool = False
graph_recall_weight: float = 1.0
graph_max_hops: int = 2
graph_entity_types: list[str] = ["Product", "Component", "Fault", "Cause", "Solution"]
```

### 4.6 验收方式

阶段 1 结束时执行以下检查，全部通过才算「预留到位」：

```bash
# 1. 业务代码里没有任何 graph 相关的 if/else 分支（靠空对象而非条件判断）
grep -rn "neo4j\|graph" src/shopkeeper_brain/pipeline/ src/shopkeeper_brain/api/   # 应无业务判断

# 2. NullGraphStore 被实际注册为默认实现
uv run python -c "from shopkeeper_brain.storage.factory import get_graph_store; print(type(get_graph_store()))"
# 期望输出 NullGraphStore

# 3. Milvus schema 含预留字段
uv run python scripts/inspect_schema.py    # 输出字段清单，含 entity_ids / sparse_vector
```

---

## 5. 消融实验开关设计

> **要求**：为每项技术预留独立开关，支持快速插拔，做单一变量变化的消融实验。

### 5.1 设计原则

1. **一个开关只控制一个技术点**，互不耦合。关闭任何一项，其余行为不变。
2. **开关在编排层生效，能力层不知道自己被控制** —— 避免在算法实现里散落 `if enabled`。
3. **每个开关关闭后必须有明确降级路径**，不能报错或返回空结果。
4. **报告必须记录完整开关快照** —— 否则指标不可复现，也无法判断两次结果的差异来自哪里。
5. **命令行可临时覆盖**，不改 `.env`，方便批量跑实验。

### 5.2 AblationConfig

```python
# core/ablation.py
@dataclass(frozen=True)
class AblationConfig:
    """消融实验开关。每个字段独立控制一项技术，关闭后走降级路径。"""

    # 查询理解
    enable_query_rewrite: bool = True
    enable_hypothetical_document: bool = False

    # 召回
    enable_dense_recall: bool = True
    enable_sparse_recall: bool = True
    enable_graph_recall: bool = False          # 阶段 5

    # 后处理
    enable_fusion: bool = True
    enable_rerank: bool = True

    # 编排
    enable_self_correction: bool = False       # 阶段 6

    def fingerprint(self) -> str:
        """配置指纹，写入评测报告，保证指标可复现"""
        ...
```

`RAGPipeline` 构造时接收 `AblationConfig`，编排层据此决定走哪些节点。

### 5.3 降级路径

| 开关 | 关闭后的行为 |
|---|---|
| `enable_query_rewrite` | 使用原始 query，跳过改写节点 |
| `enable_hypothetical_document` | 使用原始 query，不生成假设文档 |
| `enable_dense_recall` | 只走稀疏召回（若稀疏也关闭则抛配置错误） |
| `enable_sparse_recall` | 只走稠密召回 |
| `enable_graph_recall` | 不注册图谱检索器，退回双路 |
| `enable_fusion` | 多路结果按召回分数直接拼接排序 |
| `enable_rerank` | `NoopReranker` 透传，保持融合顺序 |
| `enable_self_correction` | 直线执行，不进入回环 |

### 5.4 命令行覆盖

```bash
# 单次实验：关掉精排
uv run python scripts/eval_retrieval.py --disable rerank

# 组合实验
uv run python scripts/eval_retrieval.py --disable rerank --enable hypothetical_document

# 批量消融：一次跑完整个矩阵
uv run python scripts/eval_retrieval.py --matrix
```

`--matrix` 按 §5.5 的实验表自动跑完所有组合，输出对比表。

### 5.5 消融矩阵（单一变量递增）

| 实验 | 开关组合 | 验证目标 |
|---|---|---|
| **A 基线** | 仅稠密召回，其余全关 | 起点参照 |
| **B** | A + 稀疏召回 | 稀疏召回的价值 |
| **C** | B + RRF 融合 | 融合的价值 |
| **D** | C + 精排 | 精排的价值 |
| **E** | D + 查询改写 | 改写的价值 |
| **F** | D + 假设性文档 | HyDE 的价值（与 E 平行对照） |

**每组只比上一组多一项技术**，这样指标差异能直接归因。F 与 E 是平行组，用来比较「改写 vs HyDE」哪个更值得。

阶段 5、6 继续追加：

| 实验 | 追加项 | 验证目标 |
|---|---|---|
| **G** | D + 图谱召回 | 图谱的价值（重点看 `multi_hop`） |
| **H** | G + 自修正回环 | Agentic 的价值与代价 |

### 5.6 报告必须包含配置快照

每份评测报告（`data/eval/reports/*.json`）必须记录：

```json
{
  "ablation_config": {
    "enable_query_rewrite": true,
    "enable_hypothetical_document": false,
    "enable_dense_recall": true,
    "enable_sparse_recall": true,
    "enable_fusion": true,
    "enable_rerank": true,
    "enable_graph_recall": false,
    "enable_self_correction": false
  },
  "config_fingerprint": "a3f9c21e",
  "eval_set_version": "v1.0",
  "metrics": { },
  "latency_p95_ms": 350
}
```

**没有配置快照的指标没有意义** —— 无法判断两次结果的差异来自算法还是配置。

---

## 6. 评测体系设计

### 6.1 两类评测，成本差 100 倍

| | 检索指标 | 生成质量指标（RAGAS） |
|---|---|---|
| 测什么 | 检索出的 chunk 对不对 | 生成的答案好不好 |
| 怎么算 | 纯本地计算，比对黄金 chunk | 要调 LLM 当裁判打分 |
| 成本 | **零** | 每条问题 3~5 次 LLM 调用 |
| 耗时 | 80 条几秒 | 80 条几分钟 |
| 随机性 | 无，结果稳定 | 有，同样输入结果会浮动 |
| 适合 | **每改一次就跑** | 只在关键节点跑 |

这个成本差异决定了评测的排布方式：**便宜的那类尽早建、频繁跑；贵的那类放最后**。

### 6.2 评测集设计（80 题）

`data/eval/retrieval_set.jsonl`，每条记录：

```json
{
  "id": "q001",
  "question": "G540 怎么加装内存条？",
  "expected_doc_ids": ["doc_g540"],
  "expected_chunk_ids": ["doc_g540_c012", "doc_g540_c013"],
  "dimension": "single_hop",
  "difficulty": "medium",
  "note": "需命中硬件升级章节"
}
```

维度分布：

| 维度 | 标签 | 题数 | 占比 | 说明 | 主要验证 |
|---|---|---|---|---|---|
| 单跳事实 | `single_hop` | **32** | 40% | 单文档单章节能答 | 基础检索能力 |
| 多跳推理 | `multi_hop` | **16** | 20% | 需跨章节/跨文档组合 | 图谱、Agentic 的主战场 |
| 精确型号/故障码 | `exact_code` | **12** | 15% | 含型号、故障码、规格数值等精确词 | 稀疏检索价值、同质文档区分 |
| 表格与图片 | `table_figure` | **8** | 10% | 答案在表格或图中 | OCR 与表格解析质量 |
| 超出范围 | `out_of_scope` | **12** | 15% | 知识库无相关依据 | 拒答机制、防幻觉 |

**评测集必须 git 版本化**。标注变更要单独提交并写明原因，否则历史指标不可比。扩大规模必须新建版本号，不能原地追加。

### 6.3 评测集建设方法

> **评测集必须从文档内容长出来，不能凭空编造。** 它是一个需要人工通读文档的独立重环节，不是顺手能做完的任务。

**错误做法**：先写 80 个问题，再去文档里找答案 —— 会导致问题脱离真实语料分布，`multi_hop` 根本编不出来。

**正确做法（检索辅助标注 / pooling）**：

| 步骤 | 动作 | 依赖 |
|---|---|---|
| 1 | 通读解析后的 Markdown，按五个维度出题，写下问题 + 期望答案要点 | 索引流水线完成 |
| 2 | 对每个问题跑检索取 **top-20** 候选 | 检索能力可用 |
| 3 | 人工判断候选中哪些真正相关 → 得到黄金 chunk 集合 | 人工 |
| 4 | 落盘 `retrieval_set.jsonl`，抽样复核 | — |

pooling 是信息检索领域的标准做法，比人工盲标快数倍，且标注结果与实际检索行为对齐。

**`out_of_scope` 维度必须刻意构造**「看起来相关但文档里真没有」的问题，例如「这台设备支持无线充电吗？」（PC 说明书里没有）。随便编一个明显无关的问题没有区分度，无法验证拒答机制的真实能力。

### 6.4 各阶段评测动作

**阶段 1 —— 出题（不打分）**

此时索引完成，能读到解析后的文本了。通读文档写出 80 个问题，标上维度。
**为什么此时不做评测**：检索还没实现，没有可测的东西。

**阶段 2 —— 建基线（最重要的一步）**

1. 给 80 个问题标注黄金 chunk（用阶段 1 的检索结果辅助，见 §6.3）
2. 写 `eval_retrieval.py`，算出第一组数字：**这是起点**
3. 人工判定 20 条生成结果

**为什么必须在这个阶段建基线**：没有基线，阶段 3 之后所有「提升」都是空话。

**阶段 3 —— 第一次证明「改进有效」**

跑 §5.5 的消融矩阵，形成对比表：

| 实验 | 配置 | Recall@5 | MRR@10 | P95 延迟 |
|---|---|---:|---:|---:|
| A | 仅稠密（基线） | 55.97% | 0.4379 | 110 ms |
| B | A + 稀疏 | 60.70% | 0.4467 | 212 ms |
| C | B + RRF 融合 | 59.95% | 0.4283 | 210 ms |
| D | C + 精排 | **67.91%** | **0.5565** | 2816 ms |
| E | D + 查询改写 | 66.42% | 0.5472 | 3965 ms |
| F | D + 假设性文档 | 66.42% | 0.5117 | 12687 ms |

> E/F 都是以 D 为对照的平行实验，不是「E 再加 HyDE」。数据来自 67 道
> 可比题、CPU 查询嵌入 + `DENSE_SEARCH_EF=512`；A 是重新基线，不要拿
> v2.1 的 50.75% 直接和 A 比。

**这张表就是「看到指标提升」的地方。** 每次改动都跑一次，成本为零。

**阶段 4 —— 不评测**

只做服务化和前端，不碰检索逻辑。跑一次评测确认数字没变（防止重构引入回归）即可。

**阶段 5 —— 验证图谱是否真的有用**

重点看 `multi_hop` 维度有没有涨、其余维度有没有退化。图谱容易「看起来有用，实际污染召回」，必须用数据说话。

**阶段 6 —— 同时量化收益和代价**

Agentic RAG 会多轮调用 LLM。**只报准确率不报代价是不诚实的**，所以额外记录：
- 平均 LLM 调用次数（基线是 1 次）
- P95 延迟

如果准确率涨 3% 但延迟翻 4 倍，这个结论要如实写进报告。

**阶段 7 —— 补齐「贵的那类」**

前面 6 个阶段测的都是检索，但「答案有没有幻觉」「答案切不切题」没测过。RAGAS 补的就是这块。它需要完整链路 + LLM 成本，所以放到最后。

### 6.5 汇总表

| 阶段 | 评测动作 | LLM 成本 | 产出 |
|---|---|---|---|
| **1** | 通读文档出题，标维度（**不打分**） | 0 | `questions_draft.jsonl` |
| **2** | 标注黄金 chunk + 跑检索指标 + 20 条人工判定 | **0** | **基线报告** |
| **3** | 跑消融矩阵（§5.5），每组只多一项技术 | **0** | 消融对比表 |
| 4 | 跑一次确认无回归 | **0** | 回归确认 |
| **5** | 重点看 `multi_hop` 增益与其它维度是否退化 | **0** | 图谱增益证明 |
| **6** | 准确率 + **LLM 调用次数** + **P95 延迟** | 低 | Agentic 收益与代价 |
| **7** | RAGAS 四指标 + 自动化报告 + 前端看板 | 中 | 完整评测体系 |

### 6.6 检索指标定义（阶段 2 落地）

| 指标 | 公式 | 说明 |
|---|---|---|
| `Recall@k` | 命中的黄金 chunk 数 / 黄金 chunk 总数 | 检索是否完整 |
| `HitRate@k` | 至少命中 1 个黄金 chunk 的问题占比 | 用户体感 |
| `MRR@10` | 首个黄金 chunk 排名的倒数均值 | 排序质量 |

三者都能**纯本地计算**，单次评测几秒完成，可以随时跑。

### 6.7 指标演进预期（诚实版）

| 阶段 | 预期变化 | 风险 |
|---|---|---|
| 2 → 2.1 | 整体 Recall@5 +7.96 pp、MRR +0.0505；`table_figure` +28.57 pp、`single_hop` +12.5 pp | **`exact_code` -12.5 pp**；解析器与切片器同时变，不能单项归因 |
| 2.1 → 3 | `exact_code` 大幅提升（稀疏召回生效）；`single_hop` 小幅提升 | 精排引入延迟 |
| 3 → 5 | `multi_hop` 提升明显 | 图谱抽取质量差会污染召回 |
| 5 → 6 | `multi_hop` 继续提升；`out_of_scope` 拒答率提升 | **`single_hop` 可能持平或略降，延迟明显上升** |
| 整体 | 总分上升，但不是每个维度都上升 | 必须分层看 |

**指标不会单调提升。** Agentic RAG 在简单问题上可能持平甚至更慢。所以指标必须按维度拆解输出，并且延迟和调用次数要一起记 —— 否则「准确率涨 3%」换来「延迟翻倍」是假提升。

---

## 7. 分阶段开发里程碑

> 每个阶段包含：目标 → 任务 → 交付物 → 验收标准。**验收标准必须全部通过**才可进入下一阶段。

---

### 阶段 0 · 工程骨架与基础设施

**目标**：建立可运行、可测试、可容器化的空壳工程。

**任务**
1. `uv init`，固定 Python 3.12，建立 `src/shopkeeper_brain` 布局，配置 ruff + pytest
2. `docker-compose.infra.yml`：Milvus standalone（含 etcd + minio）+ Attu 管理界面，基于官方编排改造
3. `settings.py`：pydantic-settings，`.env.example` 完整列出所有配置项（含 §4.5 图谱预留、§5 消融开关）
4. `core/ablation.py`：`AblationConfig` 定义
5. `utils/logging.py`：结构化日志 + `trace_id`
6. `core/`：全部领域模型（含 §4.2 预留字段）
7. `scripts/check_models.py`：校验本地 BGE-M3 / Reranker 可加载、输出维度正确
8. VitePress 骨架：首页 + 快速启动（占位）+ 架构概览（占位）
9. `Makefile` + 校验 `.vscode/tasks.json` 里的任务命令可执行
10. **Graph 预留**：定义 `BaseGraphStore`、`NullGraphStore`、`BaseEntityExtractor`、`NullEntityExtractor`、`RecallSource.GRAPH`
11. 语料从 `original-docs/` 移入 `data/raw/`

**交付物**
- 可 `uv sync` 安装的工程
- 可 `docker compose -f docker-compose.infra.yml up -d` 的基础设施
- VitePress 站点骨架
- `core/` 领域模型 + Graph 空对象实现 + `AblationConfig`
- `.vscode/` 一键运行配置

**验收标准**
- [ ] `uv sync` 无报错，`uv run pytest` 通过
- [ ] `uv run ruff check src tests scripts` 零告警
- [ ] `docker compose -f docker-compose.infra.yml up -d` 后 Milvus 健康检查通过
- [ ] Milvus 可连接并创建空 collection
- [ ] `uv run python scripts/check_models.py` 通过：确认 bge-m3 输出 **1024 维稠密 + 250002 维稀疏**，reranker 可打分
- [ ] `HF_HUB_OFFLINE=1` 下模型正常加载，不触发联网
- [ ] `core/` 中 `RetrievedChunk.graph_paths`、`ChunkMetadata.entity_ids` 字段存在
- [ ] `AblationConfig` 定义完整，8 个开关齐全
- [ ] `get_graph_store()` 返回 `NullGraphStore`
- [ ] `cd docs && npm run docs:dev` 可访问站点首页
- [ ] VS Code 中「▶ 一键启动全栈（开发）」任务可见且可执行

---

### 阶段 1 · Indexing Pipeline（含 OCR）

**目标**：把 PDF（含扫描件）变成 Milvus 里可检索的向量数据。

**任务**
1. `parsing/text_layer_detector.py`：判断 PDF 是否有文字层 → 决定走哪条解析路径
2. `parsing/pymupdf_parser.py`：有文字层的 PDF → 文本 + 页码，保留页级结构
3. `parsing/mineru_parser.py`：扫描件 OCR + 表格识别（8 份扫描件依赖它）
4. `parsing/rapidocr_parser.py`：OCR 回退方案
5. `chunking/recursive.py`：递归字符切分（chunk_size 500 / overlap 80）
6. `embedding/bge_m3_embedder.py`：本地加载，**一次输出稠密 + 稀疏**，批处理，MPS 加速
7. `storage/milvus_store.py`：建 collection（**含 §3.6 全部预留字段**）、upsert、稠密检索
8. `pipeline/indexing.py`：`IndexingPipeline` 编排，支持单文件与目录
9. `utils/hashing.py`：`file_hash`（PDF 字节）+ `content_hash`（解析文本）双哈希；重复组合并时保留全部型号与文件名
10. `scripts/ingest.py`：索引入口
11. 接入 `NullEntityExtractor`，建库时 `entity_ids` 写 `[]`
12. `scripts/inspect_schema.py`：输出 Milvus 字段清单
13. **出题（评测集步骤 1）**：通读解析后的 Markdown，按五维度出题 + 写期望答案要点（**本阶段不标黄金 chunk**）

**交付物**
- `scripts/ingest.py` 可用，扫描件与文字层 PDF 都能索引
- Milvus collection 含完整数据与全部预留字段
- 解析产物 `data/parsed/*.md`（人工通读用，OCR 结果缓存）
- 评测问题草稿（`data/eval/questions_draft.jsonl`）

**验收标准**
- [ ] `uv run python scripts/ingest.py data/raw` 成功索引，无报错
- [ ] 45 份全部入库，总 chunk 数合理（按 42.3 万字符估算约 1200~2500 条）
- [ ] **8 份扫描件成功入库**（字符数 > 0），不是静默跳过
- [ ] `text_layer_detector` 对 45 份的判定结果与 §1.3.1 一致
- [ ] 6 组重复文档合并为 6 条 Document，`product_models` 与 `file_names` 保留全部型号/文件名
- [ ] **5 份空文本扫描件未被误判为重复**（各为独立 Document）
- [ ] 随机抽 5 个 chunk：`page_no`、`heading_path`、`chunk_index` 均非空
- [ ] Milvus schema 含 §3.6.4 全部字段，含 `entity_ids`、`parent_chunk_id`、`sparse_vector`、`extra`
- [ ] `sparse_vector` 字段已建但阶段 1 暂不填充（阶段 3 启用）
- [ ] `tenant_id` 字段存在且有索引
- [ ] 用 `product_models` 过滤能分别命中 G540 / S520 Gen2 / S540
- [ ] `is_active` 软删除过滤生效
- [ ] 重复执行 `ingest.py` 不产生重复数据
- [ ] OCR 结果缓存到 `data/parsed/`，重复索引不重新 OCR
- [ ] 问题草稿覆盖五个维度，每条有 `dimension` 与期望答案要点
- [ ] 单元测试：切分边界、双哈希去重、文字层判定、metadata 完整性

---

### 阶段 2 · 最小可用问答闭环 + 检索评测基线

**目标**：能问能答，答案带引用，无依据会拒答；建立**可量化的基线**。**这是项目的第一个里程碑。**

**任务**
1. `retrieval/dense.py` + `registry.py`：单路稠密召回（接口已按多路设计）
2. `generation/litellm_client.py`：统一 LLM 调用（DeepSeek / Qwen）
3. `generation/prompts.py`：系统提示词，强制标注引用 `[1][2]`，无依据必须拒答
4. `generation/citation.py`：把 `[n]` 映射回 chunk 元数据
5. `pipeline/rag.py`：`RAGPipeline` 直线编排，**接收 `AblationConfig`**
6. `knowledge_graph/augmenter.py`：`GraphAugmenter` 接口 + no-op 实现并接线
7. `scripts/query.py`：命令行问答
8. **`evaluation/retrieval_metrics.py`**：Recall@k / MRR / HitRate 实现
9. **`scripts/eval_retrieval.py`**：跑检索指标，按维度拆解输出，**支持 `--disable` / `--enable` 覆盖开关**
10. **完成评测集（步骤 2-4）**：对每个问题跑检索取 top-20 → 人工判定相关性 → 落盘黄金 chunk（见 §6.3）
11. 20 条生成质量人工判定表（正确 / 部分正确 / 错误 / 拒答）

**交付物**
- 端到端可用的命令行问答
- `data/eval/retrieval_set.jsonl`（80 题，含黄金 chunk 标注）
- 检索评测脚本 + **基线指标报告**
- 生成质量人工判定记录

**验收标准**
- [ ] `uv run python scripts/query.py "G540 怎么加装内存"` 返回答案 + ≥1 条引用
- [ ] 每条引用包含文件名 + 页码，可回溯到原文
- [ ] 评测集 80 题，五个维度分布为 32 / 16 / 12 / 8 / 12
- [ ] 每条有 `expected_chunk_ids` 与 `dimension`
- [ ] `out_of_scope` 维度 12 题**全部拒答**，不编造内容
- [ ] 20 条生成判定中至少 15 条正确
- [ ] `uv run python scripts/eval_retrieval.py` 输出 Recall@{1,3,5}、MRR@10、HitRate@5，**按维度分别列出**
- [ ] 报告包含 `ablation_config` 完整快照与 `config_fingerprint`
- [ ] `--disable rerank` 等命令行覆盖生效
- [ ] 基线指标写入 `data/eval/reports/baseline_phase2.json`，**后续所有阶段以此为对照**
- [ ] 评测集标注经抽样复核（随机抽 10 条，黄金 chunk 判定正确率 ≥ 90%）
- [ ] 单次问答端到端耗时 < 10s（不含首次模型加载）
- [ ] `RAGState.graph_context` 字段存在且默认为空
- [ ] 集成测试：mock LLM，验证引用编号与 chunk 映射一致

---

### 阶段 2.1 · v2.1 解析、切片与图片增强（已完成）

**目标**：在不改变题集的前提下，用 MinerU + `best_practice` + 图片增强重建索引，量化相对 v2.0 的同题集变化。

**任务**
1. **MinerU 4.3 全量解析**：38/38 份 PDF 走 MinerU，不回退 PyMuPDF / RapidOCR；L420x 超时用 MinerU `txt` 模式重试。
2. **header 过滤修复**：MinerU 会把正文误判为 `header`，改为只丢弃跨页重复页眉，恢复 q018 证据。
3. **可插拔切片策略**：新增 `chunking/best_practice.py`、注册表与工厂，v2.1 使用 300 / 30。
4. **图片增强**：MinerU 抽图 → Qwen2.5-VL 标题/描述 → MinIO 上传 → URL 与描述回写 Markdown；图片不单独成 chunk。
5. **同题集评测**：`eval_retrieval.py --ids-file`，固定 v2.0 实际计分的 67 题，避免题集差异。
6. **重新标注**：按新索引重映射黄金 chunk，q018/q068 恢复；q042 的部分证据缺口单独记录。

**交付物**
- v2.1 索引：38 份文档 / 2592 chunks / 38/38 MinerU / 0 failed
- `data/eval/reports/v2.1_vs_v2.0_comparison.md`
- `data/eval/reports/v2.1_common67.json`
- `data/eval/reports/v2.1_mineru_bestpractice.json`
- `data/eval/annotation/v2_scored_ids.txt`
- 图片增强链路与 MinIO 公开只读 URL

**验收标准**
- [x] 38/38 份文档全部 MinerU，0 failed、0 skipped
- [x] 共同 67 题、88 个黄金 chunk，题号与 v2.0 完全一致
- [x] Recall@5 42.79% → 50.75%（+7.96 pp），MRR@10 0.3366 → 0.3871（+15.0%），HitRate@5 50.75% → 58.21%
- [x] q018、q068 恢复；q042 部分证据缺口已记录
- [x] `exact_code` 退化（45.83% → 33.33%）已记录；阶段 3 复核发现主要是 MPS/ef 环境放大，重基线为 62.50%，稀疏召回只再 +4.17 pp
- [x] `ruff` 零告警，141 项测试通过

**文档**：[阶段 2.1 · MinerU 与切片升级](docs/phases/phase-2.1.md)

---

### 阶段 3 · 检索增强（多路召回 + 融合 + 精排）

**目标**：显著提升召回质量，并用消融实验证明每一项技术的价值。

**任务**
1. `embedding/bge_m3_embedder.py`：启用稀疏向量输出，写入 `sparse_vector` 字段
2. `retrieval/sparse.py`：稀疏向量召回（`exact_code` 维度的救星）
3. `retrieval/fusion/reciprocal_rank_fusion.py`：RRF 融合，权重可配，支持某一路为空
4. `rerank/bge_reranker.py`：本地 cross-encoder 精排（top-50 → top-5）
5. `rerank/noop.py`：`NoopReranker`（开关关闭时透传）
6. `query/llm_rewriter.py`：型号消歧改写（针对 6 组同质文档）
7. `query/hypothetical_document.py`：假设性文档生成后检索
8. **`scripts/eval_retrieval.py --matrix`**：按 §5.5 自动跑完 A~F 六组实验
9. 全部 8 个消融开关接线并验证降级路径

**交付物**
- 双路召回 + RRF + 精排的完整检索链路
- **消融对比表**（A~F 六组，每组含指标 + 延迟）

**验收标准**
- [x] 消融矩阵 A~F 六组全部跑通，输出对比表（67 道可比题，CPU 查询嵌入 + `DENSE_SEARCH_EF=512`）
- [x] **B 优于 A**（稀疏召回有效）：Recall@5 55.97% → 60.70%（+4.73 pp）。但 `exact_code` 只 +4.17 pp，最大提升在 `single_hop`（+9.37 pp），原预期「exact_code 提升最明显」未成立
- [x] **D 优于 C**（精排有效）：Recall@5 59.95% → 67.91%（+7.96 pp）；延迟 177 ms → 2355 ms（约 13 倍），质量优先时接受，低延迟场景用 B
- [x] E 与 F 的对比结论明确：E 66.42%、F 66.42%，都低于 D 67.91%；改写整体无收益，HyDE 对 `single_hop` 有效但使 `exact_code` 从 75.00% 掉到 45.83%。默认都不开
- [x] 任一开关关闭后系统正常运行，走降级路径不报错（单测覆盖）
- [x] `ReciprocalRankFusion` 在某一路返回空时正常降级
- [x] **单一变量**：B/C/D 依次只多一项技术；E/F 都以 D 为对照，二者不是串联关系
- [x] 每份报告含 `ablation_config` 快照与 `config_fingerprint`
- [x] 单元测试：RRF 公式正确性、权重生效、各开关降级路径

**验收记录（tag `v3`）**

| 组 | 累计配置 | Recall@5 | MRR@10 | HitRate@5 | 延迟 mean |
|---|---|---:|---:|---:|---:|
| A | 稠密基线 | 55.97% | 0.4379 | 64.18% | 92 ms |
| B | A + 稀疏召回 | 60.70% | 0.4467 | 68.66% | 177 ms |
| C | B + RRF 融合 | 59.95% | 0.4283 | 67.16% | 177 ms |
| D | C + 精排 | **67.91%** | **0.5565** | **76.12%** | 2.35 s |
| E | D + 查询改写 | 66.42% | 0.5472 | 74.63% | 3.35 s |
| F | D + HyDE | 66.42% | 0.5117 | 73.13% | 6.84 s |

完整分维度数据、失败分析与复现命令见
[阶段 3 报告](docs/phases/phase-3.md)。

---

### 阶段 4 · 服务化与前端

**目标**：从命令行升级为可演示的 Web 应用。

**任务**
1. `api/app.py`：FastAPI 应用工厂，统一异常处理、CORS、请求日志中间件
2. `api/deps.py`：依赖注入单例（RAGPipeline、IndexingPipeline）
3. 路由：`health` / `documents`（上传、列表、删除）/ `chat`（SSE 流式）/ `retrieve`（调试）
4. **Swagger 完善**：每个端点配 `tags`、`summary`、`description`、`response_model`、错误码示例
5. **`api/stream/`：AI SDK UI Message Stream Protocol 适配**（见 §9.3）
6. 前端：Next.js 16 App Router + AI SDK 7 + AI Elements + shadcn/ui
   - 对话页：`useChat` 流式、`Sources` 组件展示引用、`Reasoning` 展示检索过程
   - 文档管理页：上传、列表、索引状态、删除
   - 检索调试页：输入 query 查看各路召回、融合、精排全过程 + **消融开关实时切换**
7. 前端 `lib/api.ts`：封装后端调用

**交付物**
- FastAPI 服务 + 完整 Swagger 文档
- Next.js 前端（3 个页面，评测看板留到阶段 7）

**验收标准**
- [x] `http://localhost:8000/docs` 可访问 Swagger UI，所有端点有中文说明与示例
- [x] `http://localhost:8000/redoc` 可访问
- [x] 前端能完成：上传文档 → 等待索引 → 提问 → 流式看到答案 → 展开引用
- [x] SSE 流式输出正常，中途可中断
- [x] **前端 `useChat` 能直接消费后端流**（协议适配正确）
- [x] `Sources` 组件正确渲染引用来源（文件名 + 页码）
- [x] 上传重复文件返回明确提示，不静默失败
- [x] 所有错误返回统一 JSON 结构（`code` / `message` / `trace_id`）
- [x] 前端 `npm run build` 通过，`npm run typecheck` 零类型错误
- [x] **跑一次评测确认指标与阶段 3 一致**（服务化不应改变检索行为）

---

### 阶段 5 · Graph RAG（知识图谱接入）（已完成）

**目标**：启用阶段 0-2 预留的 Graph 能力，实现三路召回。**验证「预留设计不需重构」。**

**任务**
1. `deploy`：加入 `neo4j:5.26.34-community` 容器
2. `knowledge_graph/schema.py`：定义实体/关系类型（Product / Component / Feature / Fault / Cause / Solution）
3. `knowledge_graph/llm_extractor.py`：LLM 抽取实体关系（结构化输出）
4. `storage/neo4j_store.py`：实现 `BaseGraphStore`，替换 `NullGraphStore`
5. `retrieval/graph.py`：实体链接 + 多跳查询，注册为第 3 路
6. `knowledge_graph/augmenter.py`：给已召回 chunk 附加图谱关系链，用于答案解释
7. 索引流程加入抽取步骤，回填 `entity_ids`
8. 消融实验 G：验证图谱召回价值

**交付物**
- Neo4j 知识图谱 + 三路召回
- 图谱关系链可视化（前端调试页）

**验收标准**
- [x] **关键验收：阶段 1-4 的 `pipeline/`、`api/`、`core/` 代码零修改**（仅新增抽取器注入点与 `RetrievalSource` 枚举值，无 `if` 分支）
- [x] `enable_graph_recall=true` 后图谱召回生效，关闭后自动退回双路
- [ ] **`multi_hop` 维度指标明显提升**，其余维度不退化（实测 46.88% → 46.88%，未达成；`single_hop` +3.12 pp）
- [x] 答案中包含图谱关系链说明，可解释
- [x] `entity_ids` 字段已填充（阶段 1 建表时已预留该字段；本轮为验证 schema 与全量语料执行了重新灌库，不是为加字段而重建）
- [x] 图谱抽取失败时降级为双路召回，不影响可用性（23 个窗口失败，索引 0 失败）
- [x] 消融实验 G 报告完整，含图谱一路的独立贡献（D → G：Recall@5 +1.47 pp）
- [x] 前端调试页可查看图谱关系链

**验收结果**：45 文件 → 38 文档、2,592 切片；图谱 2,862 实体 / 4,028 关系，切片实体覆盖 98.1%；抽取 1,241 次调用、费用 ≈ ¥2.36；D → G Recall@5 68.38% → 69.85%。`multi_hop` 未提升的根因与改进方向见[阶段 5 · 知识图谱](docs/phases/phase-5.md)。

---

### 阶段 6 · Agentic RAG（LangGraph 自修正闭环）

**目标**：引入真正的「环」，让系统在检索质量不佳时自我修正。

> **为什么到这一步才上图**：阶段 2-5 的流程是直线（改写 → 召回 → 融合 → 精排 → 生成），普通函数足够。LangGraph 唯一不可替代的能力是**环**，本阶段引入自修正闭环时才是「因为需要而用」。

**任务**
1. `orchestration/state.py`：`RAGState`（含 `graph_context` 预留字段）
2. `orchestration/nodes/`：拆分为独立节点
   - `rewrite` / `retrieve` / `fuse_and_rerank` / `evaluate_context` / `generate` / `verify_grounding`
3. `orchestration/edges.py`：条件路由
   - 上下文质量不达标 → 回到 `rewrite` 重试（最多 2 次）
   - 超过重试上限 → 走拒答分支
4. `orchestration/builder.py`：`build_rag_graph()`，节点可插拔
5. `RAGPipeline` 内部切换为图执行，**对外接口不变**
6. LangGraph Checkpointer：会话级记忆，支持多轮追问
7. **量化代价**：记录平均 LLM 调用次数与 P95 延迟
8. 消融实验 H：验证 Agentic 收益与代价

**交付物**
- LangGraph 状态图 + 自修正闭环
- 节点级可观测日志
- Agentic 收益/代价对比报告

**验收标准**
- [x] 构造一个「首次检索必然失败」的场景，日志可见**重试发生且 ≤ 2 次**
- [x] 重试 2 次后仍不合格则拒答，**不死循环**
- [x] `enable_self_correction=false` 后行为与阶段 5 一致（可回退）
- [x] 每个节点的输入输出状态可在日志中完整追踪
- [x] 多轮对话能正确利用上文（Checkpointer 生效）
- [x] **报告同时给出：指标变化 + 平均 LLM 调用次数 + P95 延迟**（只报指标不报代价不算通过）
- [ ] `multi_hop` 与 `out_of_scope` 维度提升；`single_hop` 维度退化需说明原因
- [x] 单元测试：条件路由逻辑、重试计数、终止条件

> **实测结论（80 题，G → H）**：机制全部达标，但指标未提升 —— Recall@5 0.6985 → 0.6765（−2.20 pp），
> `multi_hop` 持平（0.4688），`exact_code` +4.17 pp；代价是平均 LLM 调用 0.70 次、
> 平均检索轮次 1.70、P95 延迟 2943 → 14784 ms、拒答率 35%。
> 28 道题触发重试且全部拒答，日志显示多轮 `top_score` 与候选数完全相同 —— 改写未改变 top-5 排序。
> 因此「维度提升」一条未勾选。根因与下一步（保留最优轮、在 dev 划分校准阈值、改写策略改为多查询并行）
> 见 [阶段 6 实现笔记](docs/phases/phase-6.md) §5。报告：`data/eval/reports/phase6/`。

---

### 阶段 7 · RAGAS 评测与调优

**目标**：补全 LLM-as-Judge 维度，形成完整评测体系。

> 检索指标在阶段 2 已建立并贯穿全程。本阶段补的是**生成质量**维度。

**任务**
1. `evaluation/ragas_runner.py`：跑 RAGAS 四指标
   - faithfulness（答案是否被上下文支撑）
   - answer relevancy（答案是否切题）
   - context precision（检索是否精准）
   - context recall（检索是否完整）
2. `evaluation/report.py`：生成 Markdown + JSON 对比报告
3. `scripts/evaluate.py`：命令行入口
4. 前端评测看板页：指标趋势、按维度拆解、配置对比
5. 至少完成 2 轮调优并记录前后对比

**交付物**
- RAGAS 自动化评测
- 前端评测看板
- 调优前后指标对比报告

**验收标准**
- [x] `uv run python scripts/evaluate.py` 一键输出四项指标
- [x] 至少 2 轮调优，每轮有明确的「改了什么 → 指标变化」记录（实做 3 轮）
- [ ] faithfulness ≥ 0.85，context recall ≥ 0.80（达不到则记录原因与后续计划）
- [x] `out_of_scope` 维度拒答率 ≥ 90%
- [x] 评测结果可复现（固定随机种子、记录配置快照）
- [x] 前端看板能看到从阶段 2 基线到当前的指标演进曲线

> **实测结论（dev 20 题调优，test 60 题验收）**：`out_of_scope` 拒答率 66.67% → 100% 达标；
> dev 忠实度从 0.8131 提升到 0.8546，但 test 验收为 0.7389，context recall 0.7725，
> 两项均未达标。根因：`multi_hop` 与 `table_figure` 的上下文召回率分别只有 0.5569 / 0.5833，
> 固定 5 条上下文装不下多跳证据链；exact_code 上有 2 道题忠实度为 0，尚未完成逐题复核。
> 第三轮「跨资料综合」变体在 dev 上忠实度跌到 0.7875，已回退。调优记录、四轮报告与对比表
> 见 [阶段 7 实现笔记](docs/phases/phase-7.md) §5~§6，数据在 `data/eval/reports/phase7/`。

---

### 阶段 8 · 容器化编排、文档完善与收尾

**目标**：一键启动全栈，文档齐全，可对外展示。

**任务**
1. `deploy/backend.Dockerfile`：uv 多阶段构建，非 root 运行，挂载 HF 缓存
2. `deploy/frontend.Dockerfile`：Next.js standalone 构建 → nginx
3. `docker-compose.yml`：milvus + etcd + minio + neo4j + backend + frontend + docs
4. `deploy/nginx/`：API 反代、SSE 缓冲关闭（`proxy_buffering off`）
5. 健康检查与启动顺序（`depends_on` + `healthcheck`）
6. `.dockerignore` 优化镜像体积
7. VitePress 文档站补全：
   - 快速启动指南（从零到跑通，10 分钟内）
   - 架构说明（分层、两条流水线、Metadata 设计、Graph 预留、消融开关、评测体系）
   - **源码阅读指引**（推荐阅读顺序 + 每模块入口类 + 关键设计决策）
   - 各阶段实现笔记
   - **指标演进报告**（从阶段 2 基线到阶段 7 的完整曲线）
8. README：项目简介、架构图、快速启动、技术亮点、指标演进
9. 全量测试 + 端到端冒烟

**交付物**
- 一键启动的全栈容器编排
- 完整的 VitePress 文档站
- 可展示的 README

**验收标准**
- [ ] 全新机器 `git clone` → `cp .env.example .env` → `docker compose up -d` → 全部服务健康
- [ ] 浏览器访问前端，能完成「上传文档 → 提问 → 看到带引用的答案」全流程
- [ ] `curl http://localhost:8000/docs` 返回 Swagger UI
- [ ] `cd docs && npm run docs:build` 成功，产物可独立访问
- [ ] 按文档「源码阅读指引」从 `core/` 读到 `api/`，路径连续无断点
- [ ] `uv run pytest` 全绿；`ruff check` 零告警；前端 `typecheck` 零错误
- [ ] VS Code「▶ 一键启动全栈（开发）」在容器化后仍可用
- [ ] README 中的快速启动步骤被实际验证过一遍

---

## 8. API 设计

### 8.1 端点清单

| 方法 | 路径 | 说明 | 阶段 |
|---|---|---|---|
| GET | `/health` | 健康检查（含 Milvus / Neo4j / 模型连通性） | 4 |
| POST | `/api/v1/documents` | 上传文档（multipart），返回 doc_id | 4 |
| GET | `/api/v1/documents` | 文档列表（分页） | 4 |
| GET | `/api/v1/documents/{doc_id}` | 文档详情（含 chunk 数、状态） | 4 |
| DELETE | `/api/v1/documents/{doc_id}` | 删除文档及其全部 chunk | 4 |
| POST | `/api/v1/chat` | 问答（**AI SDK UI Message Stream**） | 4 |
| POST | `/api/v1/retrieve` | 仅检索（调试用，返回各路召回明细） | 4 |
| POST | `/api/v1/retrieve` | 支持 `ablation_config` 覆盖，用于消融调试 | 4 |
| GET | `/api/v1/eval/runs` | 评测运行历史 | 7 |
| POST | `/api/v1/eval/runs` | 触发评测 | 7 |

### 8.2 Swagger 规范

- 分组 `tags`：`健康检查` / `文档管理` / `问答` / `检索调试` / `评测`
- 每个端点必填：`summary`（中文短描述）、`description`（中文详述）、`response_model`
- 错误响应统一定义 `ErrorResponse` 模型，含 `code` / `message` / `trace_id`
- 关键端点附 `examples`
- 保留 `/docs`（Swagger UI）与 `/redoc` 双入口

### 8.3 统一响应结构

```json
{
  "code": "OK",
  "message": "success",
  "data": { },
  "trace_id": "a1b2c3d4"
}
```

---

## 9. 前端设计（Next.js + AI SDK）

### 9.1 页面

| 页面 | 路由 | 核心功能 |
|---|---|---|
| 对话 | `/` | 流式问答、引用展开（Sources）、检索过程（Reasoning）、历史会话 |
| 文档管理 | `/documents` | 上传、列表、索引状态、删除 |
| 检索调试 | `/debug` | 各路召回、融合、精排全过程、图谱关系链、**消融开关实时切换** |
| 评测看板 | `/evaluation` | 指标趋势、按维度拆解、配置对比（阶段 7） |

### 9.2 AI Elements 组件选型

| 组件 | 用途 |
|---|---|
| `Conversation` | 对话容器 + 自动滚动 |
| `Message` / `MessageContent` | 消息气泡 |
| `PromptInput` | 输入框 + 发送/停止 |
| `Response` | Markdown 渲染（流式安全） |
| **`Sources`** | **引用来源展示 —— 本项目核心需求** |
| `Reasoning` | 展示检索/重试过程（阶段 6 尤其有用） |
| `Suggestion` | 常见问题推荐 |
| `Loader` | 加载态 |

### 9.3 AI SDK 协议适配（关键技术点）

**架构**：FastAPI 后端直接输出 **AI SDK UI Message Stream Protocol**（SSE），前端 `useChat` 直接消费。

```
FastAPI RAGPipeline
    ↓ 内部事件流（AnswerDelta / Citation / RetrievalTrace）
api/stream/adapter.py     ← 协议适配层（唯一需要维护协议知识的地方）
    ↓ AI SDK 协议帧（text-start / text-delta / data-* / finish）
SSE (data: {...}\n\n)
    ↓
前端 useChat (@ai-sdk/react)
    ↓
AI Elements 组件渲染
```

**为什么手写适配而不是用 Python 版 AI SDK**：
- 官方 `vercel-ai-sdk` Python 包仍在 `0.0.1.dev10`，不成熟
- 协议本身只是 SSE + JSON 帧，手写成本可控
- 适配层隔离在 `api/stream/`，AI SDK 升级时只改这一个模块

**实现要点**：
1. `api/stream/protocol.py`：只负责协议帧的编码，不含业务逻辑
2. `api/stream/adapter.py`：把内部事件翻译成协议帧
3. 引用信息用 `data-citations` 自定义数据部件，前端 `useChat` 的 `message.parts` 里可直接取
4. 检索过程用 `data-retrieval-trace` 部件，供 `Reasoning` 组件展示
5. 必须设置响应头 `Content-Type: text/event-stream`、`Cache-Control: no-cache`、`X-Accel-Buffering: no`
6. **阶段 4 验收时用真实前端联调**，不要只测 curl —— 协议细节（帧顺序、结束标记）容易出错

**前端接入示例**：

```typescript
const { messages, sendMessage, status } = useChat({
  transport: new DefaultChatTransport({
    api: `${process.env.NEXT_PUBLIC_API_BASE_URL}/api/v1/chat`,
  }),
});
```

开发期用 CORS 直连后端；容器化后由 nginx 反代 `/api/*`，前端只需指向同源路径。

---

## 10. Docker 容器化与编排

### 10.1 文件清单

```
docker-compose.yml           # 全栈：milvus + etcd + minio + neo4j + backend + frontend + docs
docker-compose.infra.yml     # 仅基础设施：本地开发时用
deploy/
├── backend.Dockerfile       # uv 多阶段构建
├── frontend.Dockerfile      # Next.js standalone → nginx
├── docs.Dockerfile          # VitePress build → nginx
├── nginx/app.conf           # 前端 + API 反代
├── nginx/docs.conf          # 文档站
└── milvus/                  # 官方 standalone 编排改造
```

### 10.2 编排要点

- **开发模式**：`docker-compose.infra.yml` 起 Milvus + Neo4j，后端用 `uv run` 本地跑（热重载 + 调试器友好）
- **演示模式**：`docker-compose.yml` 全栈容器化
- **模型缓存必须挂载**（否则容器内会尝试联网下载）：
  ```yaml
  backend:
    volumes:
      - ${HF_HOME:-~/.cache/huggingface}:/models:ro
    environment:
      - HF_HOME=/models
      - HF_HUB_OFFLINE=1
  ```
- **启动顺序**：用 `healthcheck` + `depends_on: condition: service_healthy` 保证 Milvus 先就绪
- **SSE 必须关闭 nginx 缓冲**：
  ```nginx
  location /api/v1/chat {
      proxy_pass http://backend:8000;
      proxy_buffering off;
      proxy_cache off;
      proxy_read_timeout 300s;
      chunked_transfer_encoding on;
  }
  ```
- **数据卷**：Milvus、Neo4j、模型缓存、上传文件全部挂命名卷
- **非 root**：backend 容器内用普通用户运行
- **镜像瘦身**：`.dockerignore` 排除 `.venv`、`node_modules`、`data/raw`、`.git`

### 10.3 资源预估

| 服务 | 内存 |
|---|---|
| Milvus standalone（含 etcd + minio） | ~4 GB |
| Neo4j | ~2 GB |
| Backend（含 BGE-M3 + Reranker + OCR） | ~6 GB |
| Frontend / Docs（nginx） | < 200 MB |
| **合计** | **~12 GB** |

24 GB 机器有充足余量。

---

## 11. VitePress 文档站

### 11.1 目录

```
docs/
├── .vitepress/config.mts
├── index.md                  # 首页（Hero + 特性 + 快速入口）
├── guide/
│   ├── quick-start.md        # 快速启动（10 分钟跑通）
│   ├── vscode.md             # VS Code 一键运行说明
│   ├── prerequisites.md      # 环境准备（含本地模型）
│   ├── configuration.md      # 配置项说明
│   └── faq.md
├── architecture/
│   ├── overview.md           # 分层与两条流水线
│   ├── design-principles.md  # 面向对象约定
│   ├── metadata.md           # Metadata 设计（重点）
│   ├── graph-reservation.md  # Graph 预留设计
│   ├── ablation.md           # 消融实验开关
│   ├── evaluation.md         # 评测体系设计
│   └── data-model.md         # 领域模型
├── source/                   # 源码阅读指引
│   ├── reading-path.md       # 推荐阅读顺序
│   ├── core.md
│   ├── parsing-chunking.md
│   ├── embedding-storage.md
│   ├── retrieval.md
│   ├── generation.md
│   ├── pipeline.md
│   └── api-stream.md
└── phases/                   # 各阶段实现笔记
    ├── phase-0.md … phase-8.md
```

### 11.2 源码阅读指引要求

必须包含：

1. **推荐阅读顺序**：`core/` → `parsing/` → `chunking/` → `embedding/` → `storage/` → `retrieval/` → `rerank/` → `generation/` → `pipeline/` → `api/` → `orchestration/`
2. **每模块入口类**：明确「先看哪个文件」
3. **关键设计决策**：为什么这样设计、备选方案是什么
4. **每章配一个「动手改一处」练习**：让读者验证自己理解了

### 11.3 建设节奏

- **阶段 0**：搭骨架，首页 + 快速启动占位
- **每阶段结束**：补充该阶段的实现笔记与源码阅读章节
- **阶段 8**：全站校验、补充指标演进报告

---

## 12. 质量保障

| 项目 | 工具 | 要求 |
|---|---|---|
| 代码风格 | ruff | `ruff check` + `ruff format`，CI 零告警 |
| 单元测试 | pytest | 覆盖 `core/`、切片、RRF 融合、检索指标、消融开关降级路径、空对象实现 |
| 集成测试 | pytest + docker | Milvus 连通、端到端索引与问答（mock LLM） |
| 类型检查 | `tsc --noEmit` | 前端零类型错误 |
| 日志 | structlog | 结构化 + `trace_id` 贯穿请求链路 |
| 配置校验 | pydantic-settings | 启动时校验，缺配置直接报错退出 |
| 指标回归 | `eval_retrieval.py` | **每次改检索逻辑必须跑，确认无退化** |

**测试优先级**（不追求覆盖率数字，追求关键路径可靠）：
1. RRF 融合数学正确性
2. 检索指标计算正确性（Recall / MRR / HitRate）
3. **每个消融开关的降级路径**
4. 双哈希去重逻辑（尤其扫描件不被误判）
5. 切片边界与 metadata 完整性
6. 引用编号与 chunk 映射一致性
7. `NullGraphStore` / `NullEntityExtractor` 行为正确
8. 拒答逻辑（无依据必须拒答）

---

## 13. 明确不做清单（避免过度设计）

| 不做 | 理由 |
|---|---|
| 微服务拆分 | 个人项目，单进程足够；拆了只增加运维负担 |
| 消息队列（Kafka / RabbitMQ） | 索引是同步任务，量级不需要异步队列 |
| 多租户 / 权限体系 | 单用户场景，JWT 鉴权属于过度设计（**字段预留但不实现**） |
| 分布式缓存（Redis） | Milvus 本身够快，缓存收益低 |
| Kubernetes 编排 | Docker Compose 已满足需求 |
| 阶段 2-5 提前上 LangGraph | 直线流程用图是「为了用而用」，见阶段 6 |
| 全量依赖 LangChain 组件 | 自研抽象更贴合预留设计，原理更透明 |
| Milvus BM25 全文检索 | BGE-M3 已原生输出稀疏向量，一个模型解决两路 |
| BGE-M3 colbert 多向量模式 | 存储与检索成本高，收益待验证 |
| 盲目先写 80 个问题再找答案 | 问题会脱离真实语料分布，`multi_hop` 编不出来；必须通读文档出题 |
| 自研向量数据库 | 明显超出项目边界 |
| 模型微调 | 与 RAG 主题无关，收益不确定 |

---

## 14. 风险与回退方案

| # | 风险 | 概率 | 影响 | 回退方案 |
|---|---|---|---|---|
| 1 | Milvus 3.0 在 arm64 上不稳定 | 中 | 高 | 退到 `milvusdb/milvus:v2.6.27`（arm64 官方支持），pymilvus 同步降级 |
| 2 | MinerU 在 macOS arm64 装不上 | 高 | **高** | 退到 `rapidocr-onnxruntime`（纯 CPU）+ PyMuPDF 文字层；**8 份扫描件依赖它** |
| 3 | OCR 质量差（表格错乱、字符识别错误） | 中 | 高 | 人工校对 `data/parsed/*.md`；表格密集页降级为图片引用；OCR 结果缓存避免重复解析 |
| 4 | OCR 极慢（28 页扫描件） | 中 | 中 | 索引改为异步任务 + 进度条；结果缓存到 `data/parsed/` |
| 5 | 空文本扫描件被误判为重复 | 中 | 高 | **去重必须用 `file_hash`（PDF 字节哈希）**，不用提取文本哈希 |
| 6 | Neo4j Python 驱动 6.4.1 与服务端 5.26 不兼容 | 中 | 中 | 驱动退到 5.x；或服务端升到 2026.x |
| 7 | BGE-M3 稀疏向量维度 250002 超出 Milvus 限制 | 低 | 高 | 改用 Milvus BM25 全文检索；或稀疏向量降维截断 |
| 8 | AI SDK 协议适配细节出错 | 中 | 高 | 适配层隔离在 `api/stream/`；阶段 4 必须真实前端联调，不用 curl 代替 |
| 9 | AI SDK 7 / Next.js 16 生态兼容问题 | 中 | 中 | 锁到稳定组合（Next 15 + ai 5）；或降低 `ai-elements` 版本 |
| 10 | VitePress 与全局 Vite 版本冲突 | 低 | 低 | VitePress 独立 `package.json`，不共用 workspace |
| 11 | 本地模型 CPU 推理过慢 | 中 | 中 | 开启 MPS 加速；减小 batch size |
| 12 | LLM API 调用成本超预期 | 中 | 低 | 评测集先用小样本；假设性文档等多调用环节加开关 |
| 13 | 内存不足（多服务同时运行） | 低 | 中 | 分批启动；Milvus 限制 `memory.limit` |
| 14 | 图谱抽取质量差，污染召回 | 中 | 中 | 图谱一路权重调低；加相关性阈值过滤；消融开关可随时关闭 |
| 15 | Agentic 延迟翻倍但指标提升有限 | 中 | 中 | 按维度评估，只在复杂问题上启用；`enable_self_correction` 可关闭 |
| 16 | 评测集标注质量差导致指标失真 | 中 | 高 | 抽样复核；标注变更单独提交并说明；保留黄金 chunk 级标注 |
| 17 | 6 组同质文档导致召回冗余、答案混淆 | 中 | 中 | 稀疏召回精确区分型号；`product_models` 过滤；必要时去重策略升级 |

---

## 15. 里程碑总表

| 阶段 | 名称 | 核心交付物 | 关键验收 | 累计能力 |
|---|---|---|---|---|
| 0 | 工程骨架与基础设施 | 工程 + 基础设施 + 领域模型 + Graph 空对象 + `AblationConfig` + `.vscode` | Milvus 可连、模型可加载、预留字段齐 | 空壳可运行 |
| 1 | **Indexing Pipeline** | 解析（含 OCR）/切片/向量化/入库 | 45 份全入库、8 份扫描件成功、去重正确 | 数据进库 |
| 2 | **最小问答闭环 + 基线** | 单路召回 + 生成 + 引用 + 拒答 + **检索指标** | 20 题中 15 题正确、**基线指标落盘** | **能问能答 + 可量化** |
| 2.1 | **MinerU + 切片 + 图片增强** | MinerU 全量解析、`best_practice` 切片、图片描述与 MinIO | **同题集 Recall@5 +7.96 pp**、38/38 MinerU | 索引质量 |
| 3 | 检索增强 | 双路 + RRF + 精排 + 改写 + 假设性文档 | **消融矩阵 A~F 全部跑通**；D Recall@5 67.91%（tag `v3`） | 检索质量 |
| 4 | 服务化与前端 | FastAPI + Swagger + Next.js + AI SDK | 全流程 Web 可用、协议适配正确 | **可演示** |
| 5 | **Graph RAG** | Neo4j + 三路召回 | **旧代码零修改**、`multi_hop` 提升 | 多跳问答 |
| 5.1 | [多跳证据排序](docs/phases/phase-5-evidence.md) | 原文出处、按跳精排与证据组 | 记录固定五段内的证据完整率 | 多跳证据选择 |
| 5.2 | [图谱证据留存](docs/phases/phase-5-graph-ranking.md) | 手册范围、精排语境、图谱证据覆盖、分阶段名次 | 开发集单变量消融，冻结后一次检索汇总全量和两个划分 | 可追溯的证据排序 |
| 6 | **Agentic RAG** | LangGraph + 自修正闭环 | 重试 ≤ 2 次、**收益与代价同时量化** | 自我修正 |
| 7 | RAGAS 评测 | 四指标 + 前端看板 | faithfulness ≥ 0.85 | 完整评测 |
| 8 | 容器化与文档 | 全栈编排 + VitePress | 一键启动、文档完整 | **可交付** |

**关键节点**：
- 阶段 2 结束 —— 项目「活了」，且**有了第一个可对比的数字**
- 阶段 2.1 结束 —— 用 MinerU + 切片升级把同题集 Recall@5 从 42.79% 提到 50.75%，并补齐图片证据
- 阶段 3 结束 —— 第一次用数据证明「改进有效」：精排把 Recall@5 从 59.95% 提到 67.91%，稀疏召回以 +86 ms 换 +4.73 pp；改写与 HyDE 未达预期，按数据关闭
- 阶段 4 结束 —— 有完整可演示的 Web 应用
- 阶段 5 结束 —— 验证架构预留设计的正确性
- 阶段 6 结束 —— 验证 Agentic 的收益是否值得代价
- 阶段 8 结束 —— 达到简历作品标准

---

## 附录 A · 常用命令

```bash
# 环境
uv sync                                     # 安装后端依赖
uv add <pkg>                                # 新增依赖
uv run python scripts/check_models.py       # 校验本地模型
uv run pytest -q                            # 跑测试
uv run ruff check src tests scripts         # 代码检查
uv run ruff format src tests scripts        # 代码格式化

# 基础设施
docker compose -f docker-compose.infra.yml up -d      # 起 Milvus + Neo4j
docker compose -f docker-compose.infra.yml down       # 停止

# 业务
uv run python scripts/ingest.py data/raw               # 索引
uv run python scripts/query.py "G540 怎么加装内存"      # 问答
uv run python scripts/eval_retrieval.py               # 检索指标（零 LLM）
uv run python scripts/eval_retrieval.py --matrix      # 消融矩阵
uv run python scripts/eval_retrieval.py --disable rerank   # 单开关覆盖
uv run python scripts/evaluate.py                     # RAGAS 全指标

# 服务
uv run uvicorn shopkeeper_brain.api.app:app --reload  # 后端（开发）
cd frontend && npm run dev                            # 前端（开发）
cd docs && npm run docs:dev                           # 文档站（开发）

# 全栈
docker compose up -d --build                          # 一键启动
```

**VS Code 一键运行**：按 `Cmd+Shift+P` → `Tasks: Run Task` → 选「▶ 一键启动全栈（开发）」。
或按 `Cmd+Shift+B` 直接触发默认构建任务。调试按 `F5` 选择配置。

## 附录 B · 配置项清单（`.env.example`）

```ini
# ── 应用 ──
APP_ENV=dev
LOG_LEVEL=INFO

# ── LLM（云 API）──
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
LLM_API_KEY=
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_TEMPERATURE=0.1

# ── 本地模型 ──
EMBEDDING_MODEL=BAAI/bge-m3
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
HF_HOME=/Users/longyang/.cache/huggingface
HF_HUB_OFFLINE=1
EMBEDDING_DEVICE=auto
EMBEDDING_BATCH_SIZE=8

# ── Milvus ──
MILVUS_URI=http://localhost:19530
MILVUS_COLLECTION=shopkeeper_brain_chunks

# ── 解析 ──
PARSER_STRATEGY=auto          # auto / text_layer / ocr
OCR_ENGINE=mineru             # mineru / rapidocr
OCR_CACHE_DIR=data/parsed

# ── 切片 ──
CHUNK_SIZE=500
CHUNK_OVERLAP=80
CHUNK_STRATEGY=recursive

# ── 检索参数 ──
DENSE_TOP_K=30
SPARSE_TOP_K=30
GRAPH_TOP_K=20
RRF_K=60
RERANK_TOP_K=5

# ── 消融开关（单一变量实验用）──
ENABLE_QUERY_REWRITE=true
ENABLE_HYPOTHETICAL_DOCUMENT=false
ENABLE_DENSE_RECALL=true
ENABLE_SPARSE_RECALL=true
ENABLE_FUSION=true
ENABLE_RERANK=true
ENABLE_GRAPH_RECALL=false
ENABLE_SELF_CORRECTION=false

# ── 知识图谱（阶段 5 启用）──
NEO4J_ENABLED=false
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=
GRAPH_RECALL_WEIGHT=1.0
GRAPH_MAX_HOPS=2

# ── 自修正（阶段 6 启用）──
MAX_RETRY=2
CONTEXT_QUALITY_THRESHOLD=0.6

# ── 评测 ──
EVAL_SET_PATH=data/eval/retrieval_set.jsonl
EVAL_REPORT_DIR=data/eval/reports

# ── 前端 ──
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
```
