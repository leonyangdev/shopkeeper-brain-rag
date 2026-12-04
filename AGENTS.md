# AGENTS.md

> 本文件是本项目的**开发规则总纲**，对人类开发者与 AI 编码代理同等生效。
> 规划依据见 [PLAN.md](PLAN.md)；本文件只讲「怎么写」，不讲「写什么」。

---

## 1. 项目性质：学习型项目

本项目**首要目标是吃透 RAG 全链路原理**，其次才是做出可用系统。这决定了三条特殊要求：

1. **注释必须解释「为什么」，不能只解释「是什么」**
   代码本身能说清 what，但说清 why 需要注释。`# 遍历列表` 是废话注释；`# 稀疏向量维度 250002，必须用 float32 存储，否则内存翻倍` 才是有价值的注释。
2. **不引入无法解释的黑盒**
   任何依赖、算法、参数都必须能回答「它做什么、为什么选它、不用它会怎样」。答不上来就不引入。
3. **保留思考痕迹**
   关键设计决策要写进 docstring 或 `docs/architecture/`，让读者能复盘你的权衡过程，而不是只看到最终结论。

---

## 2. 架构铁律

### 2.1 分层依赖方向（不可违反）

```
api/ → pipeline/ → 能力层 → core/ → config/ · utils/
```

- **禁止反向依赖**：`core/` 不得 import 任何业务模块
- **禁止横向依赖**：能力层模块之间不得互相 import，只能由 `pipeline/` 串联
  - ❌ `retrieval/dense.py` 里 import `embedding/bge_m3_embedder.py`
  - ✅ `pipeline/rag.py` 里把 embedder 注入 retriever
- `api/` 与 `pipeline/` **只 import `base.py` 中的抽象基类**，禁止直接 import 具体实现类（切换实现只改配置）

### 2.2 面向对象三段式

每个能力模块统一结构：

```
base.py      抽象基类（ABC），只定义契约，不含实现
xxx.py       具体实现，只关心自己的算法
factory.py   注册表 + 工厂，按配置产出实例
```

### 2.3 命名：禁止自造缩写

| ✅ 正确 | ❌ 禁止 |
|---|---|
| `knowledge_graph/` | `kg/` |
| `reciprocal_rank_fusion.py` | `rrf.py` |
| `hypothetical_document.py` | `hyde.py` |
| `IndexingPipeline` | `IngestPipe` |

**例外**：业界通用标准术语保持原样 —— `api/`、`core/`、`utils/`、`BM25`、`BGE`、`LLM`、`OCR`。

### 2.4 术语约定

| 术语 | 含义 |
|---|---|
| **Indexing Pipeline**（索引流水线） | 文档 → 解析 → 切片 → 向量化 → 入库 |
| **Retrieval & Generation Pipeline**（检索生成流水线） | 提问 → 召回 → 融合 → 精排 → 生成 |

**禁止使用「离线 / 在线」** 指代这两条链路 —— 它们只是写路径与读路径的区别，与模型部署位置无关。

---

## 3. 注释规范（重点）

### 3.1 模块级 docstring

每个模块文件顶部必须有中文 docstring，说明四件事：

```python
"""Milvus 向量存储实现。

职责：封装 collection 建表、upsert、稠密/稀疏检索。

在分层中的位置：能力层 storage，实现 BaseVectorStore 契约。

设计要点：
- collection 的 schema 字段必须一次建齐 —— Milvus 加字段要重建 collection
  并重新灌数据，代价极高，因此预留字段（entity_ids / parent_chunk_id /
  sparse_vector）从阶段 1 就建好。
- 去重使用 file_hash（PDF 字节哈希）而非提取文本哈希 —— 扫描件提取结果
  是空字符串，5 份不同扫描件的文本哈希相同，会被误判为重复。
"""
```

### 3.2 类级 docstring

```python
class ReciprocalRankFusion(BaseFusion):
    """倒数排名融合（RRF）。

    公式：score(d) = Σ 1 / (k + rank_i(d))，k 默认 60。

    为什么用 RRF 而非加权分数融合：
    稠密向量余弦相似度与稀疏向量 lexical weight 的分数量纲完全不同，
    直接加权需要先做归一化，而归一化参数本身难以调优。RRF 只用排名，
    天然免疫量纲问题，k=60 是原论文的经验值。

    权衡：丢弃了分数的绝对信息 —— 当某一路整体质量明显更高时，
    RRF 无法体现。遇到这种场景应改用 WeightedFusion。
    """
```

### 3.3 方法级 docstring

公开方法必须写明：做什么、参数含义、返回、抛什么异常、**以及为什么这样做**。

```python
def fuse(
    self,
    results: dict[RecallSource, list[RetrievedChunk]],
    top_k: int,
) -> list[RetrievedChunk]:
    """融合多路召回结果，返回按 RRF 分数降序的 top_k 个 chunk。

    Args:
        results: 各召回源的结果。允许某一路为空列表或整个 key 缺失，
            对应开关关闭或该路无命中，此时自动跳过不报错。
        top_k: 返回数量上限。

    Returns:
        融合后的 RetrievedChunk 列表。同一 chunk_id 来自多路时只保留一条，
        score 为各路 RRF 分数之和，source 保留首次命中的来源。

    Raises:
        ConfigError: 所有召回源都为空且 enable_*_recall 全为 False，
            说明配置错误而非正常无命中。
    """
```

### 3.4 预留代码必须标注

所有为后续阶段预留的接口、字段、实现，必须标注**启用阶段**与**启用方式**：

```python
class NullGraphStore(BaseGraphStore):
    """空对象实现（Null Object 模式）。

    阶段 1~4 的默认实现：所有方法安全返回空值，使业务代码无需任何
    if 判断即可运行。

    阶段 5 启用方式：在 settings 中设 NEO4J_ENABLED=true，factory 会
    改为返回 Neo4jGraphStore。业务代码零修改。

    为什么用空对象而不是 if 判断：
    若在 pipeline 里写 if settings.neo4j_enabled，阶段 5 接入时就要
    改动所有调用点。空对象把差异收敛在工厂一处。
    """
```

### 3.5 禁止的注释

```python
# ❌ 复述代码
i += 1  # i 加 1

# ❌ 废话分隔符
# ========== 下面开始处理 ==========

# ❌ 过时的注释（改代码必须同步改注释）
# 使用 BM25 检索          ← 实际已改成 BGE-M3 稀疏向量

# ❌ 未完成的 TODO 不带原因
# TODO: 优化这里          ← 优化什么？为什么现在不做？

# ✅ 正确的 TODO
# TODO(阶段 5): 接入 Neo4j 后这里要改成多跳查询。当前返回单跳结果
#   是因为图谱还没建，接口保持一致便于平滑切换。
```

### 3.6 注释语言

注释与 docstring **一律使用中文**。代码标识符使用英文。异常消息面向用户，中英均可。

---

## 4. 代码规范

### 4.1 Python

| 项目 | 要求 |
|---|---|
| 版本 | Python 3.12 |
| 包管理 | `uv`（禁止 `pip install` 直接装依赖，必须走 `uv add`） |
| 格式化 | `ruff format`，行宽 88 |
| Lint | `ruff check` 必须零告警 |
| 类型注解 | 所有公开函数签名必须标注参数与返回类型 |
| 数据模型 | 领域模型用 `@dataclass(frozen=True)`，避免状态被意外篡改 |
| 异常 | 自定义异常继承自项目基类 `ShopkeeperBrainError`，不裸抛 `Exception` |
| 日志 | 用 `structlog`，禁止 `print` 调试（脚本入口除外） |
| 配置 | 全部走 `settings.py`，代码里禁止硬编码路径、模型名、阈值 |

**命名约定**：

| 类型 | 风格 | 示例 |
|---|---|---|
| 类 | PascalCase | `ReciprocalRankFusion` |
| 函数 / 变量 | snake_case | `retrieve_all` |
| 常量 | UPPER_SNAKE | `DEFAULT_RRF_K` |
| 私有成员 | 前缀单下划线 | `_weights` |
| 抽象基类 | `Base` 前缀 | `BaseRetriever` |

### 4.2 前端

| 项目 | 要求 |
|---|---|
| 框架 | Next.js 16 App Router + React 19 |
| 类型 | TypeScript 严格模式，`npm run typecheck` 必须零错误 |
| 组件 | AI Elements + shadcn/ui（复制进项目，可自由修改） |
| 样式 | Tailwind CSS，禁止写内联 style |
| 状态 | 跨页面状态用 Pinia/Context，单组件内用 useState |

### 4.3 提交前自检

```bash
uv run ruff format src tests scripts    # 格式化
uv run ruff check src tests scripts     # Lint 零告警
uv run pytest -q                        # 测试全绿
```

改了检索逻辑还必须跑：

```bash
uv run python scripts/eval_retrieval.py   # 确认指标无退化
```

---

## 5. 消融开关规则

本项目要验证每项技术的独立价值，因此开关管理有硬性要求。

### 5.1 开关清单（`core/ablation.py` 的 `AblationConfig`）

| 开关 | 控制的技术 |
|---|---|
| `enable_query_rewrite` | LLM 查询改写（型号消歧） |
| `enable_hypothetical_document` | 假设性文档生成（HyDE） |
| `enable_dense_recall` | 稠密向量召回 |
| `enable_sparse_recall` | 稀疏向量召回 |
| `enable_graph_recall` | 图谱召回（阶段 5） |
| `enable_fusion` | RRF 融合 |
| `enable_rerank` | BGE 精排 |
| `enable_self_correction` | 自修正回环（阶段 6） |

### 5.2 铁律

1. **一个开关只控制一个技术点**，互不耦合。关掉任何一项，其余行为不变。
2. **开关在编排层生效，能力层不知道自己被控制** —— 禁止在算法实现里写 `if enabled`。
3. **每个开关关闭后必须有明确降级路径**，不能报错或返回空结果。
   - 关 `enable_rerank` → `NoopReranker` 透传
   - 关 `enable_fusion` → 多路结果按分数直接拼接
   - 关 `enable_query_rewrite` → 用原始 query
4. **评测报告必须记录完整开关快照 + `config_fingerprint`**。没有快照的指标没有意义 —— 无法判断两次结果差异来自算法还是配置。
5. **新增技术必须同时新增开关**，不允许「写死了没法关」的实现。

### 5.3 单一变量原则

消融实验每组只比上一组**多一项技术**，这样指标差异才能直接归因。禁止同时改两项后声称「提升来自 X」。

---

## 6. 评测集规则

评测集是本项目的**核心资产**，直接决定所有指标的可信度。

### 6.1 规模与分布

80 题，五个维度固定分布：

| 维度 | 题数 | 占比 |
|---|---:|---:|
| `single_hop` 单跳事实 | 32 | 40% |
| `multi_hop` 多跳推理 | 16 | 20% |
| `exact_code` 精确型号/故障码 | 12 | 15% |
| `table_figure` 表格与图片 | 8 | 10% |
| `out_of_scope` 超出范围 | 12 | 15% |

### 6.2 铁律

1. **评测集必须 git 版本化**。标注变更必须单独提交，commit message 说明变更原因。
2. **禁止原地追加或修改题目**。扩大规模必须新建版本号（如 `dataset_v2.jsonl`），否则前后指标不可比。
3. **题目必须来自文档内容**。禁止凭空编造问题 —— 会导致问题脱离真实语料分布。
4. **`out_of_scope` 必须构造「看起来相关但文档里真没有」的问题**。随便编一个明显无关的问题没有区分度。
5. **黄金 chunk 标注用检索辅助（pooling）**：跑检索取 top-20 → 人工判定相关性。
6. **`expected_chunk_ids` 必须对应实际索引版本**。索引变更后需重新映射，保留题号与 PDF 证据。

### 6.3 dev / test 划分

- `dev`（20 题）：调试用，可以反复跑、可以对着它调参
- `test`（60 题）：**固定配置后只跑一次**。反复用 test 集调参等于数据泄漏，指标会虚高

---

## 7. 提交规范

### 7.1 格式

采用 [Conventional Commits](https://www.conventionalcommits.org/)。**首行遵循规范，正文可用 Markdown**：

```text
<type>(<scope>): <简短描述>

<正文，推荐用 Markdown 组织：## 小标题 / - 列表 / **强调** / `代码`>

<脚注：Refs / BREAKING CHANGE>
```

**首行禁止使用 Markdown**。`git log --oneline`、GitHub 提交列表、各种 Git 客户端都只展示首行，`**加粗**` 在那里的显示效果是四个星号而不是粗体。首行只写「做了什么」。

**正文推荐使用 Markdown**。一次非平凡的改动通常要回答三件事：为什么改、改了什么、怎么验证。用 `##` 分节后，reviewer 扫一眼就能定位到关心的部分，比大段连续文字高效得多。

### 7.2 正文要求

不强制固定小标题。正文只需讲清三件事：**改了什么、为什么改、怎么验证的**。分几段、标题叫什么，由改动本身决定 —— 改一个拼写错误不需要分三节。

要求只有一条：**尽量结构化**。用列表、小标题、代码片段代替大段连续文字，让 reviewer 能快速定位到自己关心的部分。

### 7.3 type

| type | 用途 |
|---|---|
| `feat` | 新功能 |
| `fix` | 修复 bug |
| `docs` | 文档与注释 |
| `refactor` | 重构（不改外部行为） |
| `test` | 测试 |
| `perf` | 性能优化 |
| `chore` | 构建、依赖、配置 |
| `eval` | 评测集与评测报告变更 |

### 7.4 scope

用模块名：`parsing` / `chunking` / `embedding` / `storage` / `retrieval` / `rerank` / `query` / `generation` / `knowledge_graph` / `pipeline` / `orchestration` / `api` / `evaluation` / `core` / `frontend` / `docs` / `infra`

跨多模块时用 `core` 或省略 scope。

### 7.5 示例

> 示例中的小标题只是结构示意，实际写作时按改动的复杂度调整，不必照搬。

**示例一：新功能，含取舍说明**

```text
feat(retrieval): 实现倒数排名融合

## 背景

稠密召回给的是余弦相似度，稀疏召回给的是 lexical weight，两者量纲完全不同。
直接加权求和需要先做归一化，而归一化参数本身难以调优 —— 调一个参数
往往会让另一个维度的效果变差。

## 改动

- 新增 `ReciprocalRankFusion`，公式 `score(d) = Σ 1 / (k + rank_i(d))`，k 默认 60
- 只用排名不用分数，天然免疫量纲问题
- 某一路返回空列表或整个 key 缺失时自动跳过，避免开关关闭时抛错
- 支持为每一路配置独立权重，阶段 5 接图谱后可直接调权

## 验证

- 单元测试：RRF 公式正确性、权重生效、空输入降级
- 消融实验 B → C：Recall@5 从 0.62 提升到 0.78

Refs: PLAN §5.5 消融矩阵 / 阶段 3
```

**示例二：评测集变更，单独提交**

```text
eval: 映射 dataset_v1 的 expected_chunk_ids 到阶段 1 索引

## 背景

阶段 1 索引完成，`expected_chunk_ids` 仍是空数组，检索指标无法计算。

## 改动

按 pooling 流程对 80 题跑 top-20 候选并人工判定相关性：

- `chunk_annotation_status` 由 `pending_index` 改为 `annotated`
- 不修改任何题目内容，只补 chunk 标注

## 验证

- 随机抽 10 题复核，黄金 chunk 判定正确率 9/10
- 5 份扫描件未被误判为重复文档

Refs: AGENTS §6.2
```

**示例三：修 bug，写清根因**

```text
fix(storage): 修正扫描件被误判为重复

## 背景

5 份扫描件提取文本均为空字符串，md5 完全相同，去重逻辑把它们当成了
同一份文档。结果库里只有 1 条记录，其余 4 份的型号信息全部丢失。

## 改动

- 去重依据改为 `file_hash`（PDF 字节哈希）
- `content_hash` 改为 OCR 完成后再计算，仅用于增量更新检测

## 验证

- 5 份扫描件分别入库，各为独立 Document
- 45 份语料重建索引，文档 ID 与评测集 45/45 匹配

Refs: AGENTS §3.6.6 硬性约束
```

### 7.6 规则

1. **一次提交只做一件事**。禁止「顺便改了 X」的混杂提交。
2. **每个阶段的可验收项通过后单独提交**，便于回溯。
3. **评测集变更必须单独提交**，commit type 用 `eval`，正文说明变更原因与影响。
4. **提交前必须通过 §4.3 自检**。测试不过不提交。
5. **禁止提交**：`.env`、模型权重、`original-docs/`、`data/raw/`、`data/parsed/`（已在 `.gitignore`）。
6. **不要在 commit message 里写「修改了第 X 行」这类无效信息** —— diff 本身已经说明了。

---

## 8. 明确禁止事项

| 禁止 | 理由 |
|---|---|
| 在能力层实现里写 `if settings.enable_xxx` | 开关必须在编排层生效，见 §5.2 |
| 用自造缩写命名目录或模块 | 见 §2.3 |
| 用「离线 / 在线」指代索引与检索链路 | 见 §2.4 |
| 直接 `pip install` 装依赖 | 绕过 `uv.lock`，破坏可复现性 |
| 用 `print` 调试业务代码 | 用 `structlog` |
| 硬编码路径、模型名、阈值 | 全部走 `settings.py` |
| 在 Milvus 建表后新增字段 | 加字段要重建 collection 并重新灌数据 |
| 用提取文本哈希做文档去重 | 扫描件提取为空，文本哈希相同会误判 |
| 修改 `dataset_v1.jsonl` 题目内容 | 破坏指标可比性，见 §6.2 |
| 引入无法解释用途的依赖 | 见 §1 |
| 提前使用 LangGraph（阶段 6 之前） | 直线流程用图是「为了用而用」 |

---

## 9. AI 编码代理须知

当你（AI 代理）在本项目工作时：

1. **动手前先读** [PLAN.md](PLAN.md) 确认当前阶段与验收标准，不要跨阶段实现。
2. **遵守 §2 架构铁律**，尤其不要在能力层之间横向 import。
3. **写注释时解释「为什么」**，这是学习型项目的核心要求，见 §3。
4. **新增技术必须同时新增消融开关**，见 §5.2。
5. **不要为了让测试通过而修改评测集**。评测集是度量基准，改它等于改尺子。
6. **不确定时先问**，不要自行决定架构层面的变更（分层、抽象、命名）。
7. **涉及 Git 提交时**，遵守 §7 规范；未经明确要求不要 push 或改动历史。
