# GraphRAG 检索归档

[算法与取舍](../../../../docs/architecture/graph-ranking.md) · [指标、消融与复现](../../../../docs/phases/phase-5-graph-ranking.md) · [题集说明](../../README.md)

检索评测使用 [retrieval_set.jsonl](../../retrieval_set.jsonl)。历史全量基线为 [I_hop_completion.json](../phase5_evidence/I_hop_completion.json)。两轮都用 38 本手册，返回 20 段，实际上下文最多 5 段。68 道可计分题有 89 个「题号、黄金切片」对，涉及 85 个不同切片。12 道拒答题参与耗时统计，未计入检索分。本轮没有生成答案。

## 先选报告

| 文件 | 用途 | 指纹 | Recall@5 |
|---|---|---|---:|
| [K_all.json](K_all.json) | 冻结后全量 80 道，68 道计分 | `24b0cec7` | 92.89% |
| [K_all.dev.json](K_all.dev.json) | 同一轮的开发集 20 道，17 道计分 | `24b0cec7` | 100% |
| [K_all.test.json](K_all.test.json) | 同一轮的测试集 60 道，51 道计分 | `24b0cec7` | 90.52% |

配置冻结后的命令如下，仅记录验收过程。`--report-splits` 复用已完成的检索结果。日常回归请另存到临时目录且只用 `--split dev`。

```bash
uv run python scripts/eval_retrieval.py --split all --report-splits --top-k 20 \
  --output data/eval/reports/graph_ranking/K_all.json
```

完整开关见各报告的 `ablation_config`。指纹仅覆盖消融开关和 `agentic_config`，核对运行环境还需要 `pipeline_config` 中的模型、召回深度、向量库、图谱策略与题集哈希。哈希针对题集文件，无法检测数据库内容变化。历史报告缺少后来加入的字段，不宜直接按指纹判断新旧结果是否可比。

## 开发集对照

文件名省略 `.json`。每条路径内相邻组只变一个开关。

| 路径 | 顺序 |
|---|---|
| 从阶段 5.1 开始 | `I_replay_dev` → `K_scope_dev` → `K_context_dev` → `K_dev` |
| 从带型号与语境的双路向量开始 | `K_vector_dev` → `K_graph_dev` → `K_hop_dev` → `K_context_dev` → `K_dev` |

- `I_dev` 由修改前的 main 代码生成。`I_replay_dev` 用新代码关闭三个新开关，检索分数相同。新报告额外记录了实际送评、整题精排和图路留存。
- `K_no_graph_dev` 在 K 上只关图路，验证依赖图谱的选择策略在缺少路径时可以降级。其检索分数与 `K_vector_dev` 相同。
- `K_dev` 是冻结前的独立开发集运行，与 `K_all.dev` 只有时间戳和延迟不同。后者由全量运行拆分而来。
- `graph_gold_retention` 只跟踪图路命中的黄金切片。`multi_hop_evidence.questions` 则包含全部多跳黄金切片的逐阶段名次。无记录、未命中与名次靠后需要分开看。

## 核对图召回后的流失

从仓库根目录执行。只读取两个报告，按题号和切片 ID 配对，不需要模型、数据库或再次访问测试题。用真实上下文里的 ID 做交集，避免把最终榜的前五名误当成生成器看到的五段原文。

```bash
uv run python - <<'PY'
import json
from pathlib import Path

root = Path("data/eval/reports")
runs = []
for path in ("phase5_evidence/I_hop_completion.json", "graph_ranking/K_all.json"):
    report = json.loads((root / path).read_text())
    rows = report["multi_hop_evidence"]["questions"]
    gold, graph, context = set(), set(), set()
    for row in rows:
        for chunk, rank in row["gold_ranks"]["graph"].items():
            pair = (row["id"], chunk)
            gold.add(pair)
            if rank is not None:
                graph.add(pair)
            if chunk in row["context_chunk_ids"]:
                context.add(pair)
    runs.append((gold, graph, context))

(old_gold, old_graph, old_context), (gold, graph, context) = runs
assert old_gold == gold and old_graph == graph
print("多跳黄金证据、图路命中", len(gold), len(graph))
print("图路命中且进入上下文", len(graph & old_context), "→", len(graph & context))
print("全部多跳上下文新增、丢失", len(context - old_context), len(old_context - context))
PY
```

预期输出为 `35 14`、`10 → 12`、`8 0`。K 的 14 条图路多跳命中都被向量路命中过，12 条进入上下文。I → K 改了三个开关，不能把两条新增命中归因于单独一个开关。
