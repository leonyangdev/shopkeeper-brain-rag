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
    details: 十三个独立消融开关，每组实验只比上一组多开一项技术，指标差异才能直接归因。
  - title: 预留而不重构
    details: 知识图谱的接口、字段与配置从阶段 1 就位，阶段 5 接入 Neo4j 时业务代码零修改。
  - title: 引用可校验
    details: 引用是结构化对象而非正文里的 [1]，程序可断言每个编号都能映射到真实切片。
  - title: 图片也可检索
    details: MinerU 抽图 + Qwen2.5-VL 标题/描述 + MinIO，图片 URL 回写 Markdown，随正文切片进入检索。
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

**阶段 2 · 最小问答闭环与检索基线 —— 已完成。**

| 交付物 | 内容 |
|---|---|
| 问答链路 | 稠密召回 + litellm 生成 + 引用映射 + 固定标记拒答 |
| 检索基线 | 80 题评测集，67 题计分；Recall@5 0.4279、MRR 0.3366、HitRate@5 0.5075 |
| 生成基线 | dev 20 题中 15 题正确（12 条作答 + 3 条正确拒答） |
| 评测资产 | 黄金 chunk 标注、按维度指标、完整开关快照与 `config_fingerprint` |

**阶段 2.1 · MinerU 解析、最佳实践切片与图片增强 —— 已完成。**

| 交付物 | 内容 |
|---|---|
| 解析 | 38/38 份 PDF 全部走 MinerU，0 failed；L420x 用 `standard + txt` |
| 切片 | `best_practice` 300 / 30，38 份文档共 2592 chunks |
| 图片 | Qwen2.5-VL 标题/描述 + MinIO；图片不单独成 chunk，随正文切片 |
| 同题集评测 | 同一批 67 题、88 个黄金 chunk；Recall@5 **0.5075**、MRR **0.3871**、HitRate@5 **0.5821** |
| 覆盖修复 | q018 恢复、q068 新增覆盖；`exact_code` 退化已记录 |

相对 v2.0，同一批 67 题的 Recall@5 提升 **+7.96 pp（+18.6%）**，MRR 提升
**15.0%**，HitRate@5 提升 **+7.46 pp**。`table_figure` 提升最明显，
`exact_code` 是唯一退化维度。

**阶段 3 · 检索增强与消融实验 —— 已完成**（tag `v3`）。

| 交付物 | 内容 |
|---|---|
| 稀疏召回 | BGE-M3 一次前向同时输出稠密与稀疏向量，`sparse_vector` 正式写入 Milvus |
| 融合 | `ReciprocalRankFusion`，k 与每路权重可配，单路为空自动降级 |
| 精排 | 本地 `bge-reranker-v2-m3`，融合 top-50 → 精排 top-20 → Prompt top-5 |
| 查询理解 | LLM 查询改写、HyDE，均可独立开关，失败回退原问题 |
| 消融矩阵 | A~F 六组单一变量实验，`eval_retrieval.py --matrix` 一键跑完 |
| 趋势数据 | `trend.csv` / `trend.json`，含完整开关快照与 `config_fingerprint` |

同一批 67 题的关键结果：**B 稀疏召回 60.70%**、**D 精排 67.91%**（最佳），
E 查询改写 66.42%、F HyDE 66.42%，均未超过 D。精排单项增益最大（+7.96 pp），
但延迟从 177 ms 涨到 2.35 s；稀疏召回只增加 86 ms，是性价比最高的一项。
**推荐默认配置 D**，低延迟场景用 B。

> A 组 55.97% 是统一 CPU 查询嵌入 + `ef=512` 后的重新基线；v2.1 的 50.75%
> 来自旧评测环境，两者之差不是阶段 3 的技术增益。

**阶段 4 · API 服务与前端联调 —— 已完成。**

| 交付物 | 内容 |
|---|---|
| REST API | FastAPI 工厂、CORS、请求追踪、统一错误体、Swagger `/docs` |
| 流式问答 | 后端直接输出 AI SDK UI Message Stream Protocol（SSE） |
| 文档管理 | 上传 → 异步索引 → 状态轮询 → 删除，重复内容返回 409 |
| 检索调试 | 分路召回、融合排序、最终上下文、实时消融开关 |
| 前端 | Next.js 16 App Router + AI SDK 7 + AI Elements 风格组件 |
| 质量 | 后端 195 项测试通过；前端 `typecheck` 与 `build` 通过 |

**阶段 5 · Graph RAG（知识图谱与多跳召回） —— 已完成。**

| 交付物 | 内容 |
|---|---|
| 图谱抽取 | LLM 结构化抽取，窗口切分、文档级型号锚点、单条关系容错 |
| 图谱存储 | Neo4j 5.26：2,862 实体 / 4,028 关系，切片实体覆盖 98.1% |
| 三路召回 | 稠密 + 稀疏 + 图谱，经 RRF 融合与 BGE 精排 |
| 验收 | D → G：Recall@5 **68.38% → 69.85%**（+1.47 pp），HitRate@5 +1.47 pp |
| 成本 | 全量抽取 1,241 次调用，实际 ≈ ¥2.36 |

阶段 5 的 `multi_hop` 没有提升（46.88% → 46.88%）。阶段 5.1 在同一索引、固定 5 段上下文下，把 80 题多跳 Recall@5 提升到 **52.08%**，多跳证据完整率从 **25.00% 提升到 31.25%**；整体 Recall@5 从 69.12% 到 70.34%，`single_hop` 保持 78.12% 不变。

下一步：阶段 6 · Agentic RAG 自修正闭环。

- 阅读阶段 1：[阶段 1 · Indexing Pipeline](/phases/phase-1)
- 阅读阶段 2：[阶段 2 · 问答闭环与基线](/phases/phase-2)
- 阅读阶段 2.1：[阶段 2.1 · MinerU 与切片升级](/phases/phase-2.1)
- 阅读阶段 3：[阶段 3 · 检索增强与消融](/phases/phase-3)
- 阅读阶段 4：[阶段 4 · API 与前端](/phases/phase-4)
- 阅读阶段 5：[阶段 5 · 知识图谱与多跳召回](/phases/phase-5)
- 阅读阶段 5.1：[阶段 5.1 · 多跳证据排序与证据链补全](/phases/phase-5-evidence)
- 架构：[知识图谱架构](/architecture/knowledge-graph)
