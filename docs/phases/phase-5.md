# 阶段 5 · Graph RAG（知识图谱与多跳召回）

阶段 5 把阶段 1 预留的图谱能力真正接上：索引时用 LLM 从正文抽取实体与关系写入 Neo4j，检索时把「实体链接 → 多跳关系链」作为第三路召回，与稠密、稀疏两路一起融合精排。

这一阶段最重要的验证目标不是指标涨多少，而是**预留设计确实不用重构**：`pipeline/` 只多了一个 `BaseEntityExtractor` 注入点，`RetrievalSource` 只多了一个枚举值，没有为新能力写任何 `if` 分支。

## 1. 交付物

### 能力层 `src/shopkeeper_brain/knowledge_graph/`

| 文件 | 职责 |
|---|---|
| `schema.py` | 实体/关系类型定义、端点约束、提示词 schema 描述、`SCHEMA_VERSION` |
| `model_tokens.py` | 型号识别与文档级型号发现（文件名优先，首屏正文兜底） |
| `llm_extractor.py` | 窗口切分、LLM 结构化抽取、结果聚合、按切片回填实体 |
| `persisting_extractor.py` | 装饰器式包装：抽取后写 Neo4j，把副作用收敛在能力层 |
| `entity_linker.py` | 查询文本 → 图谱实体（精确名 + 别名 + 型号归一） |
| `augmenter.py` | 给已召回切片附加关系链，供答案解释（`NoopGraphAugmenter` 为默认） |
| `null_extractor.py` | 空对象实现，`NEO4J_ENABLED=false` 时让索引流水线零分支运行 |
| `factory.py` | 按配置产出抽取器；启用时返回持久化包装 |

### 存储与检索

| 文件 | 职责 |
|---|---|
| `storage/neo4j_store.py` | `BaseGraphStore` 的 Neo4j 实现：写入实体/关系、实体名检索、多跳路径查询、按文档清理 |
| `retrieval/graph.py` | `GraphRetriever`：实体链接 → 多跳路径 → 路径末端切片 → `RetrievedChunk` |
| `pipelines/indexing.py` | 写路径新增抽取步骤，把 `entity_ids` 回填进切片元数据 |

## 2. Schema 设计

### 2.1 实体与关系（v2）

| 实体 | 语义 | 示例 |
|---|---|---|
| `Product` | 产品型号 | RS-12、UT196 |
| `Component` | 部件 | 保险丝、电池仓 |
| `Feature` | 功能/能力/规格 | 非接触交流电压测量、自动量程 |
| `Fault` | 故障现象 | 显示 OL、无法开机 |
| `Cause` | 故障原因 | 保险丝熔断 |
| `Solution` | 处置方案 | 更换保险丝 |

| 关系 | 方向 | 语义 |
|---|---|---|
| `has_component` | Product → Component | 设备由哪些部件组成 |
| `part_of` | Component → Product | 部件属于哪个设备 |
| `has_feature` | Product → Feature | 设备具备什么能力 |
| `has_fault` | Product/Component → Fault | 会出现什么故障 |
| `caused_by` | Fault → Cause | 故障由什么引起 |
| `solved_by` | Fault → Solution | 故障怎么解决 |
| `requires` | Solution → Component | 方案需要哪个部件 |
| `applies_to` | Solution → Product | 方案适用于哪个型号 |

### 2.2 为什么用封闭 schema

**封闭 schema = 实体与关系类型写死，LLM 只能在给定集合里选。**

- 好处：类型可枚举、可校验、可消融。每条关系都能核对端点类型，脏数据在 Pydantic 校验阶段就被拒掉，不会污染图谱。
- 代价：schema 没覆盖的内容抽不出来。第一版只有故障诊断五类，结果万用表这类操作手册的「测量功能、量程、精度」全部抽不出来 —— 实测 321 个窗口里 209 个返回空。

这就是 v2 增加 `Feature` / `has_feature` 的原因。扩 schema 必须同时升 `SCHEMA_VERSION`：缓存 key 包含版本号，旧结果自动失效，避免新旧 schema 混在一张图里。

### 2.3 为什么 `has_component` 和 `part_of` 各存一条边

两者语义相同、方向相反。按常理只存一条、查询时反向遍历即可，但 Neo4j 的关系索引只对出边方向有效，反向遍历会让多跳 Cypher 退化成全表扫描。多写一条边的存储成本远低于查询退化。

### 2.4 端点约束

每种关系都声明允许的端点类型，例如 `has_feature` 只允许 `Product → Feature`。LLM 把 Feature 标成 Component 时，**只丢弃这一条关系，不丢弃整个窗口** —— 早期实现整窗作废，实测会连带丢掉同窗所有正确实体。

## 3. 抽取流程

### 3.1 窗口切分

按 `heading_path` 分组，单窗口上限 `GRAPH_EXTRACT_WINDOW_CHARS`（默认 1500 字符），超长标题段继续按字符切。窗口太小会让固定系统提示词占比过高，太大则单次输出超限、实体召回变差。

### 3.2 文档级型号锚点

型号是图谱里最重要的连接键，但**不能只看文件名**：

- `万用表的使用.pdf` 文件名没有型号，封面页写着 RS-12
- 旧实现里 `product_model = None`，LLM 拿到「产品型号：未知」，RS-12 只被挂到封面那一个切片

现在的流程是先 `discover_document_model(file_name, head_text)`：文件名能识别就用文件名，否则扫正文首屏（前 2000 字）。确定的型号作为整篇文档的锚点：

1. 写进每个窗口的提示词，给抽取提供作用域
2. 作为 `Product` 实体挂到该文档**所有**切片的 `entity_ids`

效果：同一份文档的 RS-12 覆盖率从 1/34 提升到 34/34。

### 3.3 清洗与容错

- **剥离 Markdown 图片 URL**：图片地址里含 doc_id（UUID），早期版本会把 `dda777da-8ba9-...` 识别成型号，挂到 28 个切片上
- **逐条校验关系**：单条类型不合法只丢该条，其余保留
- **连续失败窗口**：同一窗口重试 `GRAPH_EXTRACT_RETRIES` 次后放弃并记日志，不阻塞整份文档

### 3.4 缓存与版本

抽取结果按「窗口文本 + schema 版本 + 提示词版本 + 模型名」缓存到 `data/graph_cache/`。这四个要素任一变化都会让缓存失效：

- 改 schema 要重抽（语义变了）
- 改提示词要重抽（输出可能变）
- 换模型要重抽（风格不同）
- 改窗口文本清洗逻辑也要重抽（文本变了）

缓存目录已加入 `.gitignore`，不进版本库。

## 4. 检索链路

```
问题 → 实体链接（精确名 / 别名 / 型号归一）
    → 多跳路径查询（GRAPH_MAX_HOPS，默认 2）
    → 路径末端 chunk_id
    → RetrievedChunk（source=graph，score=路径置信度）
    → 与稠密、稀疏一起进 RRF 融合与精排
```

- 图谱路命中为空时不报错，融合阶段自动跳过，等价于退回双路
- `enable_graph_recall=false` 时 `GraphRetriever` 根本不被调用，能力层不知道开关的存在
- 调试页可查看关系链（`graph_paths`），答案生成时也会附上关系说明

## 5. 全量验收数据

### 5.1 索引与图谱规模

| 项 | 结果 |
|---|---|
| 文件 → 文档 | 45 → 38（6 组同内容多型号合并） |
| 切片 | 2,592 |
| 索引失败 | 0 |
| 耗时 | 53.7 分钟（含解析、图片增强、抽取、嵌入） |
| 抽取调用 | 1,241 次，最终失败窗口 23 个 |
| 实际 LLM 费用 | ≈ ¥2.36（mimo-v2.6-flash） |
| 切片实体覆盖 | 2,544 / 2,592 = **98.1%** |

| 实体 | 数量 | 关系 | 数量 |
|---|---:|---|---:|
| Feature | 1,613 | has_feature | 1,921 |
| Component | 535 | has_component | 785 |
| Solution | 240 | part_of | 308 |
| Fault | 229 | has_fault | 292 |
| Cause | 167 | solved_by | 232 |
| Product | 78 | caused_by | 211 |
| | | applies_to | 180 |
| | | requires | 99 |

### 5.2 消融结果（68 题计分，top-20）

| 组 | Recall@1 | Recall@3 | Recall@5 | MRR@10 | HitRate@5 | P95 |
|---|---:|---:|---:|---:|---:|---:|
| A 稠密基线 | 21.32% | 49.51% | 56.62% | 0.4388 | 64.71% | 44 ms |
| B +稀疏 | 21.32% | 48.77% | 61.27% | 0.4475 | 69.12% | 81 ms |
| C +RRF | 19.85% | 50.49% | 60.54% | 0.4367 | 67.65% | 83 ms |
| D +精排 | 33.58% | 55.88% | 68.38% | 0.5557 | 76.47% | 2,674 ms |
| E +查询改写 | 33.58% | 56.86% | 69.12% | 0.5527 | 77.94% | 5,672 ms |
| F +HyDE | 32.84% | 54.41% | 66.91% | 0.5368 | 75.00% | 13,508 ms |
| **G +图谱** | 33.58% | 55.88% | **69.85%** | **0.5577** | **77.94%** | 2,943 ms |

**D → G（单一变量，只多图谱召回）：Recall@5 +1.47 pp，HitRate@5 +1.47 pp，MRR +0.0020，延迟 +269 ms。**

### 5.3 分维度 Recall@5（D → G）

| 维度 | D | G | 变化 |
|---|---:|---:|---:|
| `single_hop` | 78.12% | 81.25% | **+3.12 pp** |
| `multi_hop` | 46.88% | 46.88% | 0 |
| `exact_code` | 75.00% | 75.00% | 0 |
| `table_figure` | 62.50% | 62.50% | 0 |

图谱路本身很活跃：75/80 题（93.75%）能召回图谱候选，平均 18.45 个，共 3,373 条关系链。

### 5.4 阶段 5.1 的增量结果

阶段 5.1 不改变索引与召回范围，只在同一候选池里重排证据、补齐证据组，并把最终上下文预算固定为 5 段：

| 指标 | H 当前图谱基线 | I 多跳证据排序 |
|---|---:|---:|
| 整体 Recall@5 | 69.12% | **70.34%** |
| 多跳 Recall@5 | 46.88% | **52.08%** |
| 多跳证据完整率@5 | 25.00% | **31.25%** |
| `single_hop` Recall@5 | 78.12% | 78.12% |

H 固定新版 `provenance` 图谱策略但关闭五项证据开关；I 在 H 上只多开按跳精排与证据链补全。详细设计、开关与复现命令见[阶段 5.1](/phases/phase-5-evidence)。

## 6. 结论与已知问题

### 6.1 达成

- 预留设计验证通过：`pipeline/`、`api/`、`core/` 没有为图谱新增分支
- 关闭开关可退回双路，图谱为空时不报错
- 抽取失败（23 个窗口）不影响索引成功，切片仍有稠密/稀疏向量
- 调试页可查看关系链，报告含完整开关快照与 `config_fingerprint`
- Recall@5 有小幅正收益，方向正确

### 6.2 阶段 5 未达成与后续修复

**阶段 5 的 `multi_hop` 没有提升（46.88% → 46.88%），与 PLAN 的预期不符。**

- 图谱路召回率很高（93.75%），但多跳路径的终点切片在融合后没有进入 top-5
- 当前打分取「路径置信度最大值」，同一文档所有切片共享 Product 锚点时分数并列，排序退化为按 chunk_id
- 查询「型号 + 故障」这类多跳链路，召回的是「型号的部件」，而黄金切片往往是「该部件的故障处理」那一节，需要第 3 跳或更强的路径筛选

阶段 5.1 已针对前两条做改进：按跳精排让每一步分别选证据，证据链补全把路径边证据与拆开的表头/数据行补回。80 题多跳 Recall@5 从 46.88% 提升到 52.08%，但证据完整率仍只有 31.25%，说明「第 3 跳」与更强的路径筛选仍是后续工作。

### 6.3 其他观察

- **RRF 连续两阶段都是轻微负收益**（B → C 为 -0.73 pp）。当前语料下，RRF 把稀疏召回的强命中摊平了
- **查询改写 E** 只 +0.74 pp 却多 3 秒，当前模型对型号消歧的收益有限
- **HyDE F 为负**（-1.47 pp，13.5 秒），假设文档与真实手册的术语分布差距过大
- **抽取模型质量是上限**：mimo-v2.6-flash 会把 Feature 标成 Component，单文档实验里 52 个 Feature 中 48 个没有连边；全量下关系数已接近实体数，但孤立节点仍需逐节点统计
- 检索页的图谱开关曾在前端被锁死（`STAGE_LOCKED`），请求层把 `enable_graph_recall` 覆盖成 false；已修复并升级了本地偏好存储版本

## 7. 复现命令

```bash
# 1. 启动 Neo4j，并在 .env 启用 NEO4J_ENABLED
docker compose -f docker-compose.infra.yml up -d neo4j

# 2. 已有同版索引可跳过建库。历史数据用 LLM 抽取，当前默认使用本地规则。

# 3. 校验图谱规模
docker exec shopkeeper-brain-neo4j cypher-shell -u neo4j -p shopkeeperbrain \
  "MATCH (n:Entity) RETURN n.entity_type AS t, count(*) AS c ORDER BY c DESC"

# 4. 仅开发集复现旧 G，避免改写已归档的 80 题报告
GRAPH_RETRIEVAL_STRATEGY=confidence uv run python scripts/eval_retrieval.py \
  --split dev --matrix --groups G_graph --output-dir /tmp/phase5-dev

# 5. 单题调试（含关系链）
uv run python scripts/query.py "UT196 怎么测直流电压" --enable graph --show-context
```

## 8. 相关文档

- [阶段 5.2 · 图谱证据留存与消融](/phases/phase-5-graph-ranking) 可切换题集与题型，检查每个阶段的证据去向。

- [阶段 5.1 · 多跳证据排序](/phases/phase-5-evidence) —— 按跳精排、证据补全与 80 题增量结果
- [知识图谱架构](/architecture/knowledge-graph) —— schema、锚点、缓存与开关的设计取舍
- [检索调试页](/phases/phase-4) —— 三路召回、图谱关系链与指标报告页
- [评测体系](/phases/phase-3) —— A~F 矩阵的由来与指标定义