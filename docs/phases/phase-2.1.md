# 阶段 2.1 · MinerU 解析、最佳实践切片与图片增强

阶段 2.1 是阶段 2 基线上的**索引质量升级**，不改变问答链路。它同时引入两个变量：

1. **MinerU 4.3 全量解析**：38 份文档全部走 MinerU，不再用 PyMuPDF / RapidOCR 兜底。
2. **`best_practice` 切片**：300 字 / 30 重叠，替代阶段 2 的 `recursive` 500 / 80。

另加一条**图片增强**链路：MinerU 抽出的图片由本地 Qwen2.5-VL 生成标题与描述，上传 MinIO，再把图片 URL 写回 Markdown。图片不单独成 chunk、不单独检索，而是随正文切片进入索引。

> 因为解析器和切片器同时变化，本阶段衡量的是**两个变量合在一起的效果**，不能把提升单独归因给 MinerU 或 `best_practice`。

## 1. 与阶段 2 的差异

| 项目 | 阶段 2 / v2.0 | 阶段 2.1 / v2.1 |
|---|---|---|
| PDF 解析 | PyMuPDF / RapidOCR | MinerU 4.3，38/38 份 |
| L420x | PyMuPDF 兜底 | MinerU `standard + txt` |
| 切片 | `recursive` 500 / 80 | `best_practice` 300 / 30 |
| 图片 | 无 | Qwen2.5-VL 标题/描述 + MinIO，URL 回写 Markdown |
| 索引规模 | 38 份 / 1497 chunks | 38 份 / 2592 chunks |
| 检索配置 | BGE-M3 dense-only，top-20 | 同左，保持单变量对照 |

## 2. 80 题口径

80 题中 12 道 `out_of_scope` 没有黄金 chunk，检索指标本来就不适用；它们只在生成阶段评“是否拒答”。

| 维度 | 总题数 | v2.0 计分 | v2.1 计分 | 共同计分 |
|---|---:|---:|---:|---:|
| `single_hop` | 32 | 32 | 32 | 32 |
| `multi_hop` | 16 | 16 | 16 | 16 |
| `exact_code` | 12 | 12 | 12 | 12 |
| `table_figure` | 8 | 7 | 8 | 7 |
| `out_of_scope` | 12 | 0 | 0 | 0 |
| **合计** | **80** | **67** | **68** | **67** |

- v2.0 少 1 题：q068 的证据只在图片里，旧解析无对应文本，标记为覆盖缺口。
- v2.1 已补齐 q068；q018 也因 header 修复恢复。
- q042 有 1 条 page 23 证据包含率 0.229 未达阈值，但该题另有 2 个黄金 chunk，仍然计分。

主表使用 **v2.0 实际计分的 67 题**，题号与黄金 chunk 数量（88 个）完全一致，避免题集差异污染指标。

## 3. 检索指标（同一批 67 题）

| 指标 | v2.0 | v2.1 | 变化 |
|---|---:|---:|---|
| Recall@1 | 17.16% | 17.91% | +0.75 pp（+4.4%） |
| Recall@3 | 32.59% | 45.02% | +12.43 pp（+38.1%） |
| Recall@5 | 42.79% | **50.75%** | **+7.96 pp（+18.6%）** |
| MRR@10 | 0.3366 | **0.3871** | **+0.0505（+15.0%）** |
| HitRate@5 | 50.75% | **58.21%** | **+7.46 pp（+14.7%）** |
| 检索延迟 mean / p95 | 42.3 / 53.3 ms | 41.6 / 46.5 ms | -1.7% |

### 分维度

| 维度 | 题数 | Recall@5 旧 | Recall@5 新 | MRR 旧 | MRR 新 | HitRate@5 旧 | HitRate@5 新 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `single_hop` | 32 | 43.75% | 56.25% | 0.2888 | 0.3242 | 43.75% | 56.25% |
| `multi_hop` | 16 | 44.79% | 50.00% | 0.4969 | 0.5938 | 75.00% | 81.25% |
| `exact_code` | 12 | 45.83% | 33.33% | 0.2694 | 0.2897 | 50.00% | 33.33% |
| `table_figure` | 7 | 28.57% | 57.14% | 0.3036 | 0.3690 | 28.57% | 57.14% |

## 4. 怎么读这次变化

- **整体是提升**：Recall@5 +7.96 pp，MRR +15.0%，HitRate +7.46 pp。
- **主要贡献来自 `single_hop` 和 `table_figure`**：表格/图片题 Recall@5 从 28.57% 到 57.14%。
- **`exact_code` 是唯一退化维度**：Recall@5 45.83% → 33.33%，HitRate 50% → 33.33%。q054、q055、q058 从 top5 掉出，q050 新进入 top5，q057/q059 仍未召回。该维度只有 12 题，1 题命中变化约 8.3 pp，但退化是真实的，后续应单独检查表格/型号类 chunk 的召回。
- **阶段 3 复核**：用同一份 v2.1 索引、CPU 查询嵌入 + `DENSE_SEARCH_EF=512` 重跑稠密基线（A 组），`exact_code` Recall@5 为 **62.50%**，不是 33.33%。这说明上一条的退化里有相当一部分来自 MPS 浮点抖动与 ANN 近似误差，不能全部归因于 MinerU 切片。阶段 3 的稀疏召回在 A 基线上只再提升 4.17 pp；跨阶段看 `exact_code` 时应以 A 为起点，详见[阶段 3](/phases/phase-3)。
- **q018 修复**：v2.0 第 1 名，v2.1 第 2 名。MinerU 把正文误判成 `header`，旧规则整类丢弃；现在只丢弃跨页重复的 header。
- **q068 新增覆盖**：v2.0 是缺口，v2.1 第 2 名。图片描述把 “Host A/B/C、WIFI、LA2608、AC” 写回了 Markdown。

> 此前一版报告里的 55.97% 使用的是另一版索引与标注集合（q068 计入、q018 缺口、L420x 走 PyMuPDF），不能与本页的 50.75% 直接比较。

## 5. 图片增强链路

```text
MinerU zip
  ├─ markdown.md
  ├─ middle_json.json
  └─ images/
        │
        ▼
ImageEnricher
  ├─ 小图（宽或高 < 80）跳过并从 Markdown 删除
  ├─ Qwen2.5-VL 生成 {title, description}
  ├─ 压缩为 JPEG（最大宽 1600，质量 88）
  ├─ 上传 MinIO：shopkeeper-images/{doc_id}/{image_id}.jpg
  └─ Markdown 替换为 ![title](url) + 图片说明
        │
        ▼
best_practice 切片（图片不单独成 chunk）
```

设计要点：

- 图片不进入向量库，也不单独检索；标题/描述/URL 随正文切片，前端按 URL 展示原图。
- 图片描述有 sidecar 缓存（`*.desc.json`，含 `source_hash`），重复索引不重复跑模型。
- 上传失败保留原始引用，不阻断整篇文档入库。
- 图片替换后按替换位置精确修正 `page_offsets`，避免后续 chunk 页码错位。

## 6. MinerU 解析的关键修复

### 6.1 不再回退旧 OCR

`PARSER_STRATEGY=mineru` 时：

- 命令缺失直接报配置错误；
- 单文档超时只用 MinerU 的 `txt` 模式重试一次；
- 不会静默回退 PyMuPDF / RapidOCR。

L420x 的 `auto` 模式会在数字版 PDF 上挂起，`standard + txt` 39 秒完成。这仍然是 MinerU，只是跳过 OCR、直接读文字层。

### 6.2 header 不能整类丢弃

MinerU 会把部分正文（例如「注释」和项目符号段落）标成 `header`。旧实现把 `header` 整类当噪声，导致 q018 的证据消失。

现在按「同一文本在文档中出现 3 次以上」识别真正的跨页页眉，只丢弃重复项。缓存引擎名升级为 `mineru4_zip_v2`，强制旧缓存失效。

## 7. 复现命令

```bash
# 全量重建：MinerU + best_practice + 图片增强
uv run python scripts/ingest.py data/raw --recreate --dump-intermediates

# 重新标注黄金 chunk（索引变更后必须重跑）
uv run python scripts/annotate_eval_set.py

# 同一批 67 题对比
uv run python scripts/eval_retrieval.py \
  --ids-file data/eval/annotation/v2_scored_ids.txt \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction \
  --output data/eval/reports/v2.1_common67.json

# 全量 80 题
uv run python scripts/eval_retrieval.py \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction \
  --output data/eval/reports/v2.1_mineru_bestpractice.json
```

## 8. 交付物与限制

交付物：

- `data/eval/reports/v2.1_vs_v2.0_comparison.md`
- `data/eval/reports/v2.1_common67.json`
- `data/eval/reports/v2.1_mineru_bestpractice.json`
- `data/eval/annotation/v2_scored_ids.txt`
- `data/eval/generation/dev_v2.1.jsonl` / `dev_v2.1_review.md`

限制：

- 解析器与切片器同时变化，无法把提升拆分归因到其中一项。
- 两版 chunk 边界不同，Recall@k 不是跨索引的绝对可比指标；同题集只消除了“题目不同”这一层差异。
- 黄金 chunk 由“证据页 + 原文包含率”定位，不依赖检索 top-20，但边界仍受当前切片影响。
- `exact_code` 的退化已由阶段 3 复核：重基线后为 62.50%，稀疏召回只再 +4.17 pp；旧数字不能直接当作技术退化基线。

## 9. 验收自检

- [x] 38/38 份文档全部 MinerU，0 failed
- [x] 2592 chunks，图片链路无失败
- [x] 共同 67 题、88 个黄金 chunk，题号与 v2.0 完全一致
- [x] Recall@5 +7.96 pp、MRR +15.0%、HitRate +7.46 pp
- [x] q018 与 q068 恢复；q042 的部分证据缺口已记录
- [x] `exact_code` 退化已记录，未隐藏
- [x] `ruff` 零告警，141 项测试通过