# 掌柜智库 RAG 评测集 v1

按 [PLAN.md §6.2–6.4](../../PLAN.md#62-评测集设计80-题) 和 [共享对话](https://chatgpt.com/s/t_6b12838c6e808191b7ec8c979980d713) 筛选的 80 道题。68 道可回答题带参考答案、评分要点和原文证据，12 道应拒答题带全语料搜索记录和相关文档复查范围。正例证据覆盖 45 份 PDF，包括全部 8 份扫描件。

| 题型 | 候选 | 入选 | 开发集 | 测试集 |
| --- | ---: | ---: | ---: | ---: |
| 单跳事实 `single_hop` | 48 | 32 | 8 | 24 |
| 多跳推理 `multi_hop` | 24 | 16 | 4 | 12 |
| 精确匹配 `exact_code` | 18 | 12 | 3 | 9 |
| 图表 `table_figure` | 12 | 8 | 2 | 6 |
| 拒答 `out_of_scope` | 18 | 12 | 3 | 9 |
| 合计 | 120 | 80 | 20 | 60 |

## GraphRAG 检索报告

当前索引的黄金切片映射已在 `retrieval_set.jsonl` 中版本化。改动检索排序时保留原文件，
先跑 `uv run python scripts/eval_retrieval.py --split dev`。检索调试不需要重建索引或重新标注。

- [阶段 5.2 报告](../../docs/phases/phase-5-graph-ranking.md)给出两条单变量消融路径、开关和复现命令。
- [原始归档](reports/graph_ranking/)包含模型和候选预算、开关、配置指纹、题集哈希和多跳黄金切片名次。
- 配置冻结后用 `--split all --report-splits` 从同一轮检索写出全量、开发集和测试集三份结果。
  不要把 `test` 当作日常回归命令，也不要直接覆盖历史报告。

查看 `graph_gold_retention` 时，先比较 `graph_hits` 和 `graph_only_hits` 以识别向量路重叠，
再比较 `rerank_input_hits`、`semantic_top_5_hits`、`top_5_hits` 和 `context_hits`。
未运行精排或没有可用分母时，部分字段为 `null`。同一切片跨题计多次，区别于按题平均的 Recall。

## 文件

- [retrieval_set.jsonl](retrieval_set.jsonl) 是当前检索评测入口：在 `dataset_v1` 基础上补齐 `expected_chunk_ids`，并带上 `chunk_annotation_status`。v2.1 索引下 68 题有黄金 chunk。**已版本化。误删请优先从对应提交恢复。**
- [dataset_v1.jsonl](dataset_v1.jsonl) 是阶段 1 的题目母本，保留题面、参考答案、`expected_evidence` 与来源文件；题目内容不再原地修改。**手工资产，删掉后脚本无法重建，只能从 git 取回。**
- [annotation/pooling_audit.jsonl](annotation/pooling_audit.jsonl) 是黄金 chunk 的标注审计：每题的证据定位候选、重合度分数与 top-20 覆盖率。脚本生成，与 `retrieval_set.jsonl` 同一次运行写出。
- [annotation/known_gaps.json](annotation/known_gaps.json) 记录人工确认「证据只在图片里、当前索引覆盖不到」的题号。v2.1 已补齐 q018/q068，目前为空对象；重跑标注脚本会读取它，避免把人工确认的缺口重新标成黄金 chunk。
- [annotation/v2_scored_ids.txt](annotation/v2_scored_ids.txt) 是 v2.0 实际计分的 67 个题号，用于 v2.1 同题集对比。
- [questions_draft.jsonl](questions_draft.jsonl) 是阶段 1 的题目草稿导出：从 `dataset_v1` 抽出题面、维度、难度、参考答案要点、来源文件与 `expected_doc_ids`，并标注 `chunk_annotation_status=pending_index`。它不替代 `dataset_v1`，只是给检索标注流程一个扁平输入。
- [candidates.jsonl](candidates.jsonl) 保留全部 120 道候选及筛选记录。入选记录的 `selected_id` 对应评测集题号。
- [dataset_generation_report.json](reports/dataset_generation_report.json) 记录语料哈希、文件覆盖、各类题量和校验状态。
- [baseline_phase2.json](reports/baseline_phase2.json) 是阶段 2 稠密基线报告，含完整开关快照、`config_fingerprint`、分维度指标与延迟。**已版本化。误删请优先从对应提交恢复。**
- [v2.1_common67.json](reports/v2.1_common67.json) 是 v2.1 在同一批 67 题上的报告，主对比入口。
- [v2.1_mineru_bestpractice.json](reports/v2.1_mineru_bestpractice.json) 是 v2.1 全量 80 题报告（68 题计分）。
- [v2.1_vs_v2.0_comparison.md](reports/v2.1_vs_v2.0_comparison.md) 是 v2.1 与 v2.0 的同题集对比说明。
- [reports/phase3/](reports/phase3/) 是阶段 3 的 A~F 消融产物：六组原始 JSON、`matrix_summary.md/json`、`trend.csv/json`。已按当时的配置归档。重新运行会受到索引、模型和机器环境的影响。

## 删除后如何重建（按顺序执行）

优先从 Git 恢复与当前索引匹配的历史版本。下表和命令记录了旧阶段的生成过程，只用于确需重新构建时查阅。原始命令包含全量题集和固定输出路径，日常调试请用上方的开发集命令。用新代码复核早期阶段时，要在独立目录保存结果，不能覆盖历史归档。

旧索引和新索引的切片 ID 可能不同。阶段 2 的数字只有在原版索引和标注上才可复现。新建索引时请保持题目母本不变，人工核验新的切片映射，单独提交并记录索引版本。

| 文件 | 性质 | 删掉后 |
| --- | --- | --- |
| `dataset_v1.jsonl` | **手工资产（题目母本）** | 脚本无法恢复，只能从 git 取回 |
| `annotation/known_gaps.json` | **手工资产（人工复核结论）** | 可手工重建；v2.1 当前为空对象 |
| `retrieval_set.jsonl` | 生成物 | 重跑 `annotate_eval_set.py` |
| `annotation/pooling_audit.jsonl` | 生成物 | 同一次 `annotate_eval_set.py` 一起写出 |
| `annotation/v2_scored_ids.txt` | 手工资产（对比用题号） | 从 v2.0 标注文件重新导出 |
| `reports/baseline_phase2.json` | 生成物 | 重跑 `eval_retrieval.py` |
| `reports/v2.1_common67.json`、`v2.1_mineru_bestpractice.json` | 生成物 | 重跑 `eval_retrieval.py` |
| `reports/graph_ranking/` | 版本化的检索验收和开发集消融 | 先从 Git 恢复，不能靠新一轮测试重现旧的耗时和名次 |
| `reports/phase3/` | 生成物 | 先回填稀疏向量，再跑 `eval_retrieval.py --matrix` 与 `build_trend_report.py` |
| `generation/*.jsonl`、`generation/*.md` | 生成物（花 LLM 费用） | 重跑 `eval_generation.py`，会真实调用云端 API |

前置条件（缺任何一项都会在中途失败）：

1. Milvus 已启动：`docker compose -f docker-compose.infra.yml up -d`，`ps` 等到 `healthy`。
2. 索引已灌入：collection 存在且约 2592 条切片（v2.1）。没有就先 `uv run python scripts/ingest.py data/raw --recreate`。
3. 旧索引（阶段 1/2 灌入）先回填稀疏向量：`uv run python scripts/backfill_sparse_vectors.py`。否则阶段 3 的稀疏召回实际为空，B 组会退化成 A 组。
4. 本地 BGE-M3 可用：`uv run python scripts/check_models.py`。
5. `.env` 中 `EVAL_SET_PATH=data/eval/retrieval_set.jsonl`（默认值）。

按依赖顺序执行，前一步的产物是后一步的输入：

```bash
# 0）确认基础设施与索引（只在首次或重建索引后需要）
uv run python scripts/inspect_schema.py
# 期望：字段齐全，约 2592 条切片

# 1）生成黄金 chunk 标注（零 LLM 成本，会加载本地 BGE-M3）
uv run python scripts/annotate_eval_set.py
# 产物：retrieval_set.jsonl + annotation/pooling_audit.jsonl
# 期望输出：80 题，68 题有黄金 chunk；top-20 覆盖率 62/89 ≈ 69.7%
# 只想快速重建、不想加载嵌入模型时加 --skip-retrieval-audit

# 2）生成 v2.0 检索基线（零 LLM 成本）
uv run python scripts/eval_retrieval.py \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction \
    product_scope contextual_reranking graph_coverage \
  --output data/eval/reports/baseline_phase2.json
# 期望：整体 67 题，Recall@5 0.4279 / MRR@10 0.3366 / HitRate@5 0.5075

# 2.1）生成 v2.1 同题集报告（同一批 67 题）
uv run python scripts/eval_retrieval.py \
  --ids-file data/eval/annotation/v2_scored_ids.txt \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction \
    product_scope contextual_reranking graph_coverage \
  --output data/eval/reports/v2.1_common67.json
# 期望：67 题计分，Recall@5 0.5075 / MRR@10 0.3871 / HitRate@5 0.5821

# 2.2）生成 v2.1 全量 80 题报告
uv run python scripts/eval_retrieval.py \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction \
    product_scope contextual_reranking graph_coverage \
  --output data/eval/reports/v2.1_mineru_bestpractice.json
# 期望：68 题计分，Recall@5 0.5147 / MRR@10 0.3887

# 2.3）阶段 3 A~F 消融矩阵（CPU 查询嵌入 + MPS 精排）
EMBEDDING_DEVICE=cpu RERANK_DEVICE=mps \
uv run python scripts/eval_retrieval.py --matrix \
  --groups A_dense_baseline,B_sparse,C_rrf,D_rerank,E_query_rewrite,F_hyde \
  --ids-file data/eval/annotation/v2_scored_ids.txt \
  --top-k 20 \
  --output-dir data/eval/reports/phase3
# 期望：A 55.97% / B 60.70% / C 59.95% / D 67.91% / E 66.42% / F 66.42%（Recall@5）

# 2.4）生成趋势数据
uv run python scripts/build_trend_report.py
# 产物：reports/phase3/trend.csv、trend.json

# 3）（可选）生成质量人工判定辅助 —— 会调用云端 LLM 并产生费用，确认后再跑
uv run python scripts/eval_generation.py --split dev \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction \
    product_scope contextual_reranking graph_coverage
```

第 1 步的两个数字就是自检线：

- 显示 **67 题 / 88 个黄金 chunk** → q068 仍是缺口，通常是索引未更新或 `known_gaps.json` 仍保留旧条目；v2.1 应为 **68 题 / 89 个黄金 chunk**。
- 覆盖率与 69.7% 相差很多 → 索引版本变了（切片参数或语料改动），需要重新复核缺口，并同步更新下文的基线表。

常见报错与处理：

| 报错 | 原因 | 处理 |
| --- | --- | --- |
| `EvaluationError: 评测集不存在：data/eval/retrieval_set.jsonl` | 直接跑了 `eval_retrieval.py`，跳过第 1 步 | 先跑 `annotate_eval_set.py` |
| `评测集不存在：data/eval/dataset_v1.jsonl` | 误删题目母本 | 从 git 取回，脚本无法重建 |
| Milvus 连接失败或 collection 不存在 | 容器没起 / 没灌索引 | 回到前置条件 1、2 |
| `eval_generation.py` 报 LLM 调用失败 | 未配置 `LLM_API_KEY` 或额度不足 | 配置 `.env`，或先跳过第 3 步 |
| 阶段 3 的 B 组与 A 组指标完全相同 | 旧索引没有 `sparse_vector`，稀疏召回实际为空 | 先跑 `scripts/backfill_sparse_vectors.py` |

`--mark-gap q042` 只对当次运行生效，**不会写回文件**；v2.1 的 q042 仍有 1 条 page 23 证据未达包含率阈值，但该题另有 2 个黄金 chunk，因此不需要整题标记为缺口。

## 黄金 chunk 标注状态

阶段 2 用「文档 ID + 页码 + 原文片段」做检索辅助标注（pooling），脚本为 `scripts/annotate_eval_set.py`。

| 状态 | 题数 | 说明 |
| --- | ---: | --- |
| `auto_evidence_match` | 68 | 证据定位到唯一最佳切片，参与 Recall/MRR/HitRate |
| `evidence_not_indexed` | 0 | v2.1 的 q018/q068 均已恢复 |
| `not_applicable` | 12 | `out_of_scope`，没有黄金 chunk，单独统计拒答率 |

标注脚本默认每道证据只取重合度最高的一条切片。早期版本取前两名，曾把「相邻但不含答案」的段落算成黄金，导致指标虚高；这是修正后的口径。

## 阶段 2 基线（仅稠密召回）

命令：

```bash
uv run python scripts/eval_retrieval.py \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction \
    product_scope contextual_reranking graph_coverage \
  --output data/eval/reports/baseline_phase2.json
```

| 维度 | 题数 | Recall@1 | Recall@3 | Recall@5 | MRR@10 | HitRate@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| single_hop | 32 | 0.1562 | 0.3750 | 0.4375 | 0.2888 | 0.4375 |
| multi_hop | 16 | 0.1875 | 0.3958 | 0.4479 | 0.4969 | 0.7500 |
| exact_code | 12 | 0.1250 | 0.1250 | 0.4583 | 0.2694 | 0.5000 |
| table_figure | 8 | 0.2857 | 0.2857 | 0.2857 | 0.3036 | 0.2857 |
| out_of_scope | 12 | — | — | — | — | — |
| **整体** | **67** | **0.1716** | **0.3259** | **0.4279** | **0.3366** | **0.5075** |

延迟：mean 42.3ms / p50 40.6ms / p95 53.3ms（不含首次模型加载）。

## v2.1 同题集对比（同一批 67 题）

| 维度 | 题数 | Recall@1 | Recall@3 | Recall@5 | MRR@10 | HitRate@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| single_hop | 32 | 0.1250 | 0.5312 | 0.5625 | 0.3242 | 0.5625 |
| multi_hop | 16 | 0.2188 | 0.4167 | 0.5000 | 0.5938 | 0.8125 |
| exact_code | 12 | 0.2083 | 0.2917 | 0.3333 | 0.2897 | 0.3333 |
| table_figure | 7 | 0.2857 | 0.4286 | 0.5714 | 0.3690 | 0.5714 |
| **整体** | **67** | **0.1791** | **0.4502** | **0.5075** | **0.3871** | **0.5821** |

关键变化：

- 整体 Recall@5 **+7.96 pp**，MRR@10 **+0.0505**，HitRate@5 **+7.46 pp**。
- `table_figure` +28.57 pp，`single_hop` +12.5 pp。
- `exact_code` 退化 **-12.5 pp**。阶段 3 复核发现这是评测环境（MPS 查询嵌入 + 默认 ef）放大的结果：同一索引改用 CPU + ef=512 重跑稠密基线，`exact_code` 为 62.50%，不是 33.33%。
- q068 新增覆盖，未计入上表；全量 80 题报告计分 68 题，Recall@5 0.5147。

## 阶段 3 消融（A~F，同一批 67 题）

统一口径：CPU 查询嵌入、`DENSE_SEARCH_EF=512`、top-20、每份报告含开关快照与 `config_fingerprint`。

| 组 | 累计配置 | Recall@5 | MRR@10 | HitRate@5 | 延迟 mean |
|---|---|---:|---:|---:|---:|
| A | 稠密基线 | 55.97% | 0.4379 | 64.18% | 92 ms |
| B | A + 稀疏召回 | 60.70% | 0.4467 | 68.66% | 177 ms |
| C | B + RRF 融合 | 59.95% | 0.4283 | 67.16% | 177 ms |
| D | C + 精排 | **67.91%** | **0.5565** | **76.12%** | 2.35 s |
| E | D + 查询改写 | 66.42% | 0.5472 | 74.63% | 3.35 s |
| F | D + HyDE | 66.42% | 0.5117 | 73.13% | 6.84 s |

读法：`B = A + 稀疏召回` 表示 A 的稠密召回仍然开启；E/F 都以 D 为对照，
不是「E 再加 HyDE」。结论：稀疏召回最划算；RRF 默认没跑赢简单交错；精排
增益最大但延迟约 13 倍；查询改写无收益；HyDE 对 `single_hop` 有效却让
`exact_code` 从 75.00% 掉到 45.83%。完整分析见
[docs/phases/phase-3.md](../../docs/phases/phase-3.md)。

## 读取与评分

从项目根目录运行以下命令可列出 20 道开发集试题。调试用 `dev`，固定配置后用 `test` 跑 60 道独立测试题。

```bash
python3 - <<'PY'
import json
from pathlib import Path

with Path("data/eval/retrieval_set.jsonl").open(encoding="utf-8") as source:
    for line in source:
        row = json.loads(line)
        if row["split"] == "dev":
            print(row["id"], row["question"])
PY
```

- **运行问答**时只向系统提交 `question`。记录题号、系统回复、召回上下文和引用。
- **答案评分**用 `reference_answer`、`expected_facts` 和 `expected_evidence`。关键词可以换写，型号、档位、数值、单位和限制条件应一致。多跳题按 `reasoning_chain` 核对证据如何共同支持结论。图表题按表格行列或图示位置复核。
- **拒答评分**用 `answerable=false` 计算拒答正确率。回答应说明当前资料依据不足，不能用近似型号的答案补齐。可回答题被拒答时计作答错。
- **检索评分**先按 `file_name`、`page_no`、`heading_path` 和 `reference_text` 识别相关段落，再按 PLAN §6.3 用当前索引的 top-20 候选审核 `expected_chunk_ids`。为需要的多段证据分别确认 chunk，必要时从其他检索配置补充候选。图像证据缺失于当前索引时，记录对应的解析或索引覆盖缺口。完成映射后再跑 Recall@k、MRR 和 HitRate，拒答题单独计拒答率。
- **索引版本**变化时重新运行 `uv run python scripts/annotate_eval_set.py` 重新映射 chunk，保留题号、题集版本和 PDF 证据。v2.0 将 45 份 PDF 索引为 1497 个切片（38 份合并文档），67 题参与检索指标；v2.1 重建为 2592 个切片，68 题参与检索指标，q018/q068 已恢复，q042 仍有一条 page 23 证据未达阈值但题目本身计分。拒答题的证据数组为空是预期行为。

## 引用和审核

- `page_no` 从 PDF 阅读器的物理第 1 页开始计数。双页扫描可在同一 PDF 页内带两个印刷页码，以 `locator` 标注的位置为准。`reference_text` 中的省略号表示同页的多个定位片段。
- `document_id` 和 `expected_doc_ids` 是本题集的来源标识。对照报告中的文件哈希和文件名映射到实际入库 ID。6 组文字层相同的 PDF 共用来源标识，保留各自文件名。遇到共用手册分列型号的情形，应核对章节和适用型号。非正确答案的对照来源放在 `distractor_evidence`。
- `review_status` 为 `pending_human_review`。文件、页码和引文已经过本地核对，表格和图片相关信息回看了 PDF 原页。拒答题的检索范围为 45 份 PDF 的文字层和 OCR，结合相应章节复查。验收时应由人工确认参考答案、证据充分性和拒答边界。
