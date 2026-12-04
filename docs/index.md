---
layout: home

hero:
  name: 掌柜智库
  text: 面向企业 IT 设备说明书的 RAG 知识库
  tagline: 带页码引用的问答，无依据时明确拒答
  actions:
    - theme: brand
      text: 快速启动
      link: /guide/quick-start
    - theme: alt
      text: 看懂架构
      link: /architecture/overview

features:
  - title: 两条流水线
    details: Indexing Pipeline 负责把 PDF 变成可检索向量；Retrieval & Generation Pipeline 负责召回、融合、精排与生成。
  - title: 每项技术都可关闭
    details: 八个独立消融开关，每组实验只比上一组多开一项技术，指标差异才能直接归因。
  - title: 预留而不重构
    details: 知识图谱的接口、字段与配置从阶段 1 就位，阶段 5 接入 Neo4j 时业务代码零修改。
  - title: 引用可校验
    details: 引用是结构化对象而非正文里的 [1]，程序可断言每个编号都能映射到真实切片。
---

## 当前进度

**阶段 0 · 工程骨架与基础设施 —— 已完成**（tag `v0`）。

| 交付物 | 内容 |
|---|---|
| 工程骨架 | Python 3.12 + `uv` + ruff + pytest，`src/shopkeeper_brain/` 布局 |
| 基础设施 | `docker-compose.infra.yml`：Milvus standalone + etcd + minio + Attu |
| 领域模型 | `core/` 全部实体、元数据与 Graph 预留字段 |
| 消融开关 | `AblationConfig` 八个开关，默认值可导出为快照 |
| 图谱预留 | `BaseGraphStore` / `NullGraphStore`、`BaseEntityExtractor` / `NullEntityExtractor` |
| 校验脚本 | `check_models.py`、`check_milvus.py`、`verify_eval_doc_ids.py` |
| 文档站 | VitePress 骨架，容器内随一键启动一起运行 |
| 开发体验 | `Makefile` 收口常用命令，`.vscode` 一键启动 / 停止 |

**阶段 1 · Indexing Pipeline —— 已完成。**

| 交付物 | 内容 |
|---|---|
| 解析 | PyMuPDF 文字层 + RapidOCR 扫描件，8 份扫描件全部识别，结果缓存 |
| 切分 | 标题感知递归切分，500 字 / 80 重叠，保留页码与 `heading_path` |
| 向量化 | BGE-M3 本地推理（MPS / CUDA / CPU），阶段 1 写 1024 维稠密向量 |
| 存储 | Milvus 30 字段 schema，含 `entity_ids` / `sparse_vector` 预留 |
| 流水线 | 45 份 PDF → 38 份文档（6 组多型号合并）→ 1497 个切片 |
| 评测资产 | 80 题草稿 `data/eval/questions_draft.jsonl`，五维分布固定 |
| 测试 | 79 项单元测试 + 4 项 Milvus 集成测试 |

验收结果：索引失败 0、索引 doc_id 与评测集 38/38 对齐、型号过滤分别命中
G540 / S520 Gen2 / S540、软删除过滤生效、重建幂等、`ruff check` 零告警。

下一步：阶段 2 · Retrieval Pipeline，先用稠密单路召回建立基线，再按单一变量
加入稀疏召回、RRF 与精排，用 `Recall@k` / `MRR` / `HitRate` 观测每一步增益。

- 阅读阶段 1 的实现细节与取舍：[阶段 1 · Indexing Pipeline](/phases/phase-1)
- 想看数据流与 schema：[Indexing Pipeline 架构](/architecture/indexing)
