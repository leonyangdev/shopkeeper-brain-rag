# 阶段 1 · Indexing Pipeline

**状态：已完成。**

> v2.1 已默认切换为 MinerU 解析 + `best_practice` 切片，并增加图片增强；
> 本文记录阶段 1 的原始实现与验收，作为历史基线保留。v2.1 的差异见
> [阶段 2.1](/phases/phase-2.1)。

目标：把 45 份 PDF（含 8 份扫描件）稳定解析、切片、向量化并写入 Milvus，
同时把阶段 3~5 需要的 schema 字段与接口提前建好。

## 交付物

| 交付物 | 位置 |
|---|---|
| 解析层 | `parsing/`：文字层探测、PyMuPDF、RapidOCR、MinerU 适配器、缓存、文件名元数据 |
| 切分层 | `chunking/`：标题感知的递归切分 |
| 向量化 | `embedding/`：BGE-M3 本地加载（MPS / CUDA / CPU） |
| 向量存储 | `storage/base.py`、`storage/milvus_store.py`、`storage/factory.py` |
| 索引流水线 | `pipeline/indexing.py` |
| 入口脚本 | `scripts/ingest.py`、`scripts/inspect_schema.py` |
| 评测集草稿 | `data/eval/questions_draft.jsonl`（80 题，五维分布） |
| 测试 | 79 项单元测试 + 4 项 Milvus 集成测试 |

## 使用方式

```bash
# 全量重建索引（先删 collection）
uv run python scripts/ingest.py data/raw --recreate

# 日常增量索引（同一文档先删后写，幂等）
uv run python scripts/ingest.py data/raw

# 只解析与切片，不加载模型、不写库（快速验证解析质量）
uv run python scripts/ingest.py data/raw --dry-run

# 跳过扫描件
uv run python scripts/ingest.py data/raw --no-ocr
```

检查 schema、预留字段与型号过滤：

```bash
uv run python scripts/inspect_schema.py
```

## 验收结果

| 验收标准 | 结果 |
|---|---|
| 45 份 PDF 全部成功索引，无失败 | 45 份文件 → 38 份文档，失败 0 |
| 8 份扫描件 OCR 后字符数 > 0 | 全部成功；OCR 结果已缓存 |
| 6 组重复文档合并后 `product_models` 保留全部型号 | 6 组全部合并，型号取并集 |
| 索引中的 doc_id 与评测集 `expected_doc_ids` 对齐 | 38/38，无缺失、无多余 |
| 每个 chunk 有 `page_no` / `heading_path` / `chunk_index` | 抽样检查全部非空且页码正确 |
| 切片总量合理（1200~2500） | 1497 块，平均约 280 字/块 |
| schema 含 `entity_ids` / `sparse_vector` 等预留字段 | 30 个字段，预留字段齐全 |
| `product_models` 过滤分别命中 G540 / S520 Gen2 / S540 | 三个型号均有命中 |
| `is_active` 软删除过滤生效 | 检索默认不可见，恢复后可见 |
| 重复执行不产生重复数据 | 同文档重跑后切片数不变 |
| 单元测试通过 | 79 项通过 |
| `ruff check` | 零告警 |

## 关键设计取舍

### 为什么 OCR 默认 RapidOCR，而不是 MinerU

RapidOCR 模型随包分发、纯 CPU 可跑，满足「8 份扫描件稳定入库」。
MinerU 的表格结构还原更强，但依赖体积大、模型需要额外下载，阶段 1 引入
会拖慢迭代。两个引擎实现同一契约，阶段 2 评测表格题时再切换。

### 为什么短节要合并

第一版实现「每节至少一个 chunk」，2 万字的手册切出 271 块、平均 77 字。
大量碎片会让检索排序被短文本淹没。改为「标题仍是优先切分点，但相邻短节
可合并」，同一份文档降到约 70 块。

### 为什么文档级字段冗余到切片行

Milvus 的过滤只能作用于当前 collection 的标量字段。把 `product_models`、
`brand` 等冗余到每个切片行，才能实现「在 G540 的手册里找内存安装」这类
组合过滤。代价是存储放大，换来的是过滤能力。

## 已知限制

- MinerU 适配器未在本机验证（依赖未安装），默认路径不会走到它。
- RapidOCR 对双栏排版按「同一水平带左右拼接」处理，不完全等于人眼阅读顺序；
  当前语料以单栏手册为主。
- 表格目前按纯文本保留，没有结构化行列信息；阶段 2 评测 `table_figure`
  维度时再评估是否需要 MinerU 或专用表格解析。
- `token_count` 是启发式估算（汉字按字、英文按词），只用于统计，不用于模型截断。

## 下一步

阶段 2 · Retrieval Pipeline：先用稠密单路召回出基线，再逐步加稀疏、RRF、
精排，按 `Recall@k` / `MRR` / `HitRate` 做单一变量消融。