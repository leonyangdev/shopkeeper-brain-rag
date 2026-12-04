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

## 文件

- [dataset_v1.jsonl](dataset_v1.jsonl) 是检索和生成共用的 80 题入口。
- [questions_draft.jsonl](questions_draft.jsonl) 是阶段 1 的题目草稿导出：从 `dataset_v1` 抽出题面、维度、难度、参考答案要点、来源文件与 `expected_doc_ids`，并标注 `chunk_annotation_status=pending_index`。它不替代 `dataset_v1`，只是给检索标注流程一个扁平输入。
- [candidates.jsonl](candidates.jsonl) 保留全部 120 道候选及筛选记录。入选记录的 `selected_id` 对应评测集题号。
- [dataset_generation_report.json](reports/dataset_generation_report.json) 记录语料哈希、文件覆盖、各类题量和校验状态。

## 读取与评分

从项目根目录运行以下命令可列出 20 道开发集试题。调试用 `dev`，固定配置后用 `test` 跑 60 道独立测试题。

```bash
python3 - <<'PY'
import json
from pathlib import Path

with Path("data/eval/dataset_v1.jsonl").open(encoding="utf-8") as source:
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
- **索引版本**变化时重新映射 chunk，保留题号、题集版本和 PDF 证据。阶段 1 已将 45 份 PDF 索引为 1497 个切片（38 份合并文档）；`expected_chunk_ids` 仍为空，状态为 `pending_index`，需要在阶段 2 建立基线后用 top-20 候选做 pooling 标注。拒答题的证据数组为空是预期行为。

## 引用和审核

- `page_no` 从 PDF 阅读器的物理第 1 页开始计数。双页扫描可在同一 PDF 页内带两个印刷页码，以 `locator` 标注的位置为准。`reference_text` 中的省略号表示同页的多个定位片段。
- `document_id` 和 `expected_doc_ids` 是本题集的来源标识。对照报告中的文件哈希和文件名映射到实际入库 ID。6 组文字层相同的 PDF 共用来源标识，保留各自文件名。遇到共用手册分列型号的情形，应核对章节和适用型号。非正确答案的对照来源放在 `distractor_evidence`。
- `review_status` 为 `pending_human_review`。文件、页码和引文已经过本地核对，表格和图片相关信息回看了 PDF 原页。拒答题的检索范围为 45 份 PDF 的文字层和 OCR，结合相应章节复查。验收时应由人工确认参考答案、证据充分性和拒答边界。
