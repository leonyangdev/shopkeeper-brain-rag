# 阶段 3.2 · 倒数排名融合（RRF）

这一章验证：**在 B 组「稠密 + 稀疏、按名次交错」之上，把合并方式换成 RRF**。其他开关不变。

> **组定义：C = B + RRF 融合**。C 仍然同时开启稠密与稀疏两路，只是把 B 的「按名次交错」换成 RRF 打分合并。

## 1. 算法与实现

公式：

```text
score(d) = Σ weight_i / (k + rank_i(d))
```

- 只用排名，不用原始分数。稠密余弦相似度与稀疏 lexical weight 量纲不同，直接加权需要先归一化，而归一化参数本身难以调优。
- 同一 chunk 在多路命中时分数相加：两路都认为相关的结果，应排在只有一路支持的结果之前。
- `k` 默认 60（原论文经验值）；权重每路默认 1.0，可通过配置调整。
- 同分按 `chunk_id` 排序，保证同样输入每次输出一致。

关键代码：

- [reciprocal_rank_fusion.py](file:///Users/longyang/development/python-workspace/rag/src/shopkeeper_brain/retrieval/fusion/reciprocal_rank_fusion.py)
- [pipeline/rag.py](file:///Users/longyang/development/python-workspace/rag/src/shopkeeper_brain/pipeline/rag.py)

## 2. 指标（B 交错 → C RRF）

### 2.1 整体

| 指标 | B 交错拼接 | C + RRF（k=60，等权） | 变化 |
|---|---:|---:|---:|
| Recall@1 | 21.64% | 18.66% | -2.98 pp |
| Recall@3 | 48.01% | 49.75% | +1.74 pp |
| Recall@5 | **60.70%** | 59.95% | **-0.75 pp** |
| MRR@10 | **0.4467** | 0.4283 | **-0.0184** |
| HitRate@5 | **68.66%** | 67.16% | **-1.49 pp** |
| 延迟 mean / p95 | 177.4 / 212.4 ms | 176.8 / 210.3 ms | 基本不变 |

### 2.2 分维度

| 维度 | 题数 | Recall@5 B | Recall@5 C | MRR B | MRR C |
|---|---:|---:|---:|---:|---:|
| `single_hop` | 32 | 65.62% | 65.62% | 0.3315 | **0.3477** |
| `multi_hop` | 16 | **47.92%** | 44.79% | **0.5839** | 0.4995 |
| `exact_code` | 12 | 66.67% | **75.00%** | **0.6022** | 0.5861 |
| `table_figure` | 7 | **57.14%** | 42.86% | **0.3929** | 0.3635 |

## 3. 怎么读这次变化

RRF 不是「开了就涨」：

- **`exact_code` 明显受益**：Recall@5 66.67% → 75.00%。型号/故障码题里，稠密与稀疏同时命中的 chunk 是强信号，RRF 的「多路共识加分」正好放大它。
- **`single_hop` 的 MRR 小幅提升**：0.3315 → 0.3477，说明排在前面的共识结果更准。
- **`multi_hop` 和 `table_figure` 明显退化**：`multi_hop` Recall@5 -3.13 pp、MRR -0.0844；`table_figure` Recall@5 -14.29 pp、MRR -0.0294。这两类题的正确答案常常只在稠密一路出现，而 RRF 会让「两路都在中游」的候选压过「稠密第一名」的候选。
- **整体略低于 B**：Recall@5 -0.75 pp、MRR -0.0184、HitRate -1.49 pp。

一句话：**RRF 改变了「哪些维度赢」，但没有让整体变好**。

## 4. 参数扫描

`k=60` 是原论文针对多路、深列表的经验值；本语料只有两路、每路 20~30 条，可能不适合。为了确认不是「默认参数没调好」，在 dev 集（17 道计分题）上做了小范围扫描（CPU 嵌入 + ef=512，关闭精排）：

| k | 稀疏权重 | Recall@5 | MRR@10 | HitRate@5 |
|---:|---:|---:|---:|---:|
| 10 | 1.0 | **72.55%** | 0.4765 | **82.35%** |
| 10 | 1.5 | 70.59% | 0.4828 | 76.47% |
| 10 | 2.0 | 70.59% | **0.5304** | 76.47% |
| 30 | 1.5 | 70.59% | 0.4732 | 76.47% |
| 30 | 2.0 | 70.59% | 0.4765 | 76.47% |
| 60 | 1.0 | 70.59% | 0.4662 | 76.47% |
| 60 | 2.0 | 70.59% | 0.4765 | 76.47% |

dev 只有 17 道计分题，1 道题就约 5.9 pp，不能据此下强结论。把最好的两个配置放到完整 67 题上复核：

| 配置 | Recall@5 | MRR@10 | HitRate@5 |
|---|---:|---:|---:|
| B 交错拼接 | **60.70%** | **0.4467** | **68.66%** |
| C 默认 RRF（k=60，等权） | 59.95% | 0.4283 | 67.16% |
| C RRF（k=10，等权） | 60.45% | 0.4326 | 68.66% |
| C RRF（k=10，稀疏权重 2.0） | 59.95% | 0.4319 | 67.16% |

调低 `k` 到 10 能把 RRF 从 59.95% 拉回 60.45%，几乎追平交错拼接，但 MRR 仍低 0.0141。**即使调参，RRF 也没有在这份语料上超过简单交错。**

## 5. 推荐

- **默认保留 RRF 实现**，但不要把它当成「必然优于简单拼接」的结论；本阶段的数据不支持这个说法。
- **如果开启精排**，RRF 与交错拼接对最终 top-20 完全等价：诊断组 `D_alt_interleave_rerank` 与 `D_rerank` 的 Recall@5/MRR/HitRate 完全相同。因为精排会把 50 条候选全部重排，融合阶段的顺序被洗掉。
- **如果部署轻量模式（关闭精排）**，优先用交错拼接；若坚持 RRF，把 `rrf_k` 调到 10 左右，并接受 MRR 的小幅下降。
- 阶段 5 接入图谱第三路后，RRF 的「多路共识」价值可能重新出现；届时需要重新做三路消融，不能直接沿用两路结论。

## 6. 复现命令

```bash
# 默认 RRF
EMBEDDING_DEVICE=cpu RERANK_DEVICE=mps \
uv run python scripts/eval_retrieval.py \
  --ids-file data/eval/annotation/v2_scored_ids.txt \
  --top-k 20 \
  --enable dense sparse fusion \
  --disable rerank query_rewrite hypothetical_document graph self_correction \
  --output data/eval/reports/phase3/C_rrf.json

# k=10、等权
EMBEDDING_DEVICE=cpu RERANK_DEVICE=mps RRF_K=10 RRF_WEIGHT_SPARSE=1.0 \
uv run python scripts/eval_retrieval.py \
  --ids-file data/eval/annotation/v2_scored_ids.txt \
  --top-k 20 \
  --enable dense sparse fusion \
  --disable rerank query_rewrite hypothetical_document graph self_correction \
  --output data/eval/reports/phase3/C_rrf_k10_w1.0.json
```

## 7. 限制

- dev 集太小，参数扫描只能作为方向性证据；完整 67 题的复核才是主结论。
- 参数扫描与主矩阵使用同一批评测题，不是独立测试集；这里的目标是解释现象，不是宣称一个泛化最优参数。
- RRF 的权重只调了稀疏一路，没有系统搜稠密权重；三路图谱接入后需要重新设计权重。如果后续要正式调参，应固定 test 集、只用 dev 调参。