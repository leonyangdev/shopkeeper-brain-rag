# 阶段 2 · 最小问答闭环与检索基线

> 本文记录 **v2.0 基线**，保留用于后续对比。v2.1 已在此基础上更换
> MinerU 解析与 `best_practice` 切片，并补齐 q068；同题集结果见
> [阶段 2.1 · MinerU 与切片升级](/phases/phase-2.1)。阶段 3 已把当时
> 文中提到的稀疏召回、融合与精排全部实现，实测见
> [阶段 3 · 检索增强](/phases/phase-3)。

阶段 2 的目标不是「做得准」，而是**把从问题到引用答案的整条链路跑通，并给后续每一项技术留下可对比的基线**。

## 交付物

| 交付物 | 位置 |
|---|---|
| 检索抽象与稠密召回 | `retrieval/base.py`、`retrieval/dense.py`、`retrieval/registry.py` |
| LLM 抽象与 litellm 实现 | `generation/base.py`、`generation/litellm_client.py` |
| Prompt、引用映射、拒答 | `generation/prompts.py`、`generation/citation.py`、`generation/generator.py` |
| 图谱增强空实现 | `knowledge_graph/augmenter.py` |
| 检索生成流水线 | `pipeline/rag.py` |
| 评测集加载、指标、报告 | `evaluation/dataset.py`、`evaluation/retrieval_metrics.py`、`evaluation/report.py` |
| 命令行问答 | `scripts/query.py` |
| 检索评测 | `scripts/eval_retrieval.py` |
| 黄金 chunk 标注 | `scripts/annotate_eval_set.py` |
| 生成质量判定辅助 | `scripts/eval_generation.py` |
| 稠密基线报告 | `data/eval/reports/baseline_phase2.json` |
| 20 题生成判定表 | `data/eval/generation/dev_phase2_review.md` |

## 链路

```text
问题
  → DenseRetriever（BGE-M3 稠密向量 + Milvus 余弦检索）
  → RetrieverRegistry（阶段 2 只注册 1 路，接口按 N 路设计）
  → RAGPipeline（按 AblationConfig 选择召回来源、截断上下文）
  → NoopGraphAugmenter（原样返回，graph_context 恒为空）
  → AnswerGenerator（Prompt → LLM → 拒答识别 → 引用映射）
  → Answer（正文 + Citation + 状态）
```

`RAGState` 在阶段 2 就保留了 `graph_context` 字段并默认为空元组，阶段 5 接入 Neo4j 后无需改调用方。

## 关键决策

### 1. 阶段 2 的基线只开稠密召回

`AblationConfig` 的默认值仍按完整系统设计（稀疏、融合、精排默认开启），但阶段 2 这些实现尚不存在。基线命令显式关闭它们：

```bash
uv run python scripts/eval_retrieval.py \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction \
  --output data/eval/reports/baseline_phase2.json
```

这样报告里的开关快照与实际执行完全一致，阶段 3 的指标提升才能归因到新加的技术。若忘记关闭，流水线会打印「以下开关在阶段 2 尚未实现，本次被忽略」的告警。

### 2. 没有精排时，上下文取 25 条而不是 5 条

`RERANK_TOP_K=5` 的前提是前面有一道精排把 50 条压到 5 条。阶段 2 没有精排，取 5 会把排在第 9、12、15 位的正确段落挡在 Prompt 外，导致本可回答的问题被拒答。因此新增 `GENERATION_CONTEXT_TOP_K=25`：先用覆盖面换取可答性，阶段 3 精排上线后，开启精排时已改走 `RERANK_TOP_K=5`，该值只在精排关闭时生效。

代价是 Prompt 变长（实测约 8k tokens），但 DeepSeek Flash 的单次调用仍在可接受范围内。

### 3. 拒答用固定标记，不靠关键词猜

系统提示词要求模型在资料不足时只输出 `INSUFFICIENT_EVIDENCE`。程序据此把回答转成 `AnswerStatus.REFUSED`，用户看到的是正常中文拒答文案。这样拒答率可以被精确统计，而不是靠「无法」「没有」等词做模糊匹配。

### 4. 引用映射由程序完成，不让模型写文件名

模型只输出 `[1]`、`[2]` 编号，程序把编号映射回 `chunk_id`、文件名、页码。越界编号（如只有 5 条资料却引用 `[9]`）会被记录为 warning，因为它是幻觉的强信号。

### 5. 黄金 chunk 标注取「唯一最佳」

标注脚本按「文档 ID + 页码范围 + 原文片段重合度」定位切片。早期版本把前两名都标成黄金，结果把相邻但不含答案的段落也算成命中，指标虚高。现在每道证据只取重合度最高的一条。

q068 的证据只存在于 PDF 图片中，文本层没有对应内容，因此标记为 `evidence_not_indexed`，不参与检索指标，并在报告中单独列出。v2.1 已用 MinerU 抽图 + 视觉描述补齐该题。

## 阶段 2 稠密基线

| 维度 | 题数 | Recall@1 | Recall@3 | Recall@5 | MRR@10 | HitRate@5 |
|---|---:|---:|---:|---:|---:|---:|
| single_hop | 32 | 0.1562 | 0.3750 | 0.4375 | 0.2888 | 0.4375 |
| multi_hop | 16 | 0.1875 | 0.3958 | 0.4479 | 0.4969 | 0.7500 |
| exact_code | 12 | 0.1250 | 0.1250 | 0.4583 | 0.2694 | 0.5000 |
| table_figure | 8 | 0.2857 | 0.2857 | 0.2857 | 0.3036 | 0.2857 |
| out_of_scope | 12 | — | — | — | — | — |
| **整体** | **67** | **0.1716** | **0.3259** | **0.4279** | **0.3366** | **0.5075** |

延迟：mean 42.3ms / p50 40.6ms / p95 53.3ms（不含首次模型加载）。

解读：

- `exact_code` 的 Recall@1 只有 0.125，说明纯稠密向量对型号、故障码这类精确 token 很不敏感 —— 这正是阶段 3 增加稀疏召回的直接动机。
- `table_figure` 偏低，除具体型号问题外，还受图片证据未入索引影响（q068）。这是 v2.0 解析层的已知缺口，v2.1 已补齐；对比时需注意索引版本。
- `multi_hop` 的 HitRate@5 较高但 Recall@5 一般：多跳题往往有 2 条以上证据，命中一条容易，全部命中难。

## 生成质量（dev 20 题）

`scripts/eval_generation.py` 把系统回答、引用与参考答案并排落盘，人工逐条判定。口径：

- 正确：关键结论、型号、数值与限制条件与参考答案一致
- 部分正确：结论方向对但遗漏关键步骤或条件
- 错误：与资料冲突、应作答却拒答、应拒答却作答

阶段 2 结果见 `data/eval/generation/dev_phase2_review.md`。当前 20 题中 15 题正确（12 条作答 + 3 条 `out_of_scope` 正确拒答），达到「至少 15 条正确」的验收线。

未通过的 5 条：

| 题号 | 现象 | 原因 |
|---|---|---|
| q023 | 应作答却拒答 | 正确切片排在 12 位，25 条上下文中噪声较多，模型选择拒答 |
| q026 | 应作答却拒答 | 正确切片排在 15 位，同类噪声问题 |
| q045 | LLM 连续返回空文本 | 多跳比较题输出不稳定，已加空文本重试，仍偶发 |
| q054 | 应作答却拒答 | 型号专属的「B730 系列外观」在合并手册中与 B530 高度相似，正确切片被淹没 |
| q068 | 应作答却拒答 | 证据只在图片里，v2.0 索引无对应文本；v2.1 已补齐 |

q033 的判定说明：回答给出了「管理→设备管理→恢复出厂设置」与「192.168.1.1/255.255.255.0 同子网」两个关键结论，但未明确写出「避开 .1」。按「核心结论与限制条件基本一致」计为正确；若按严格口径可降为部分正确，会影响一条计数，需在人工复核时确认。

这些问题恰好对应阶段 3 的精排与稀疏召回要解决的方向，不应在阶段 2 用调 Prompt 的方式掩盖。

## 常用命令

```bash
# 端到端问答
uv run python scripts/query.py "在 CB304n 的管理页面，怎么把现在的配置另存成文件？"

# 关闭阶段 2 未实现的开关，跑稠密基线
uv run python scripts/eval_retrieval.py \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction

# 调试：只看前 5 条、打印上下文
uv run python scripts/query.py "..." --context-top-k 5 --show-context

# 重新生成黄金 chunk 标注（索引变更后必须重跑，已知缺口读 known_gaps.json）
uv run python scripts/annotate_eval_set.py

# 生成质量判定
uv run python scripts/eval_generation.py --split dev \
  --disable sparse fusion rerank query_rewrite hypothetical_document graph self_correction
```

## 踩过的坑

| 现象 | 原因 | 处理 |
|---|---|---|
| LLM 调用前卡 5 秒 | litellm 启动时联网拉取模型价格表 | 设置 `LITELLM_LOCAL_MODEL_COST_MAP=True`，用本地备份 |
| httpx 报缺少 socksio | 本机 HTTP(S)_PROXY 是 SOCKS 代理 | `uv add "httpx[socks]"` |
| 正确切片明明在索引里却检索不到 | 黄金 chunk 标注把第 2 名也算进去，指标虚高 | 每道证据只取唯一最佳切片 |
| 证据页码与 chunk 页码差 2 页 | PDF 印刷页码与物理页码不一致 | 按页找不到时整篇文档再匹配一次 |
| 图片中的文字检索不到 | 解析只取文本层 | 记为 `evidence_not_indexed`，阶段 3/8 再补图片解析 |

## 验收自检

- [x] 45 份源 PDF 的 80 题评测集，五维度分布 32/16/12/8/12
- [x] 68 道可回答题中 67 题有 `expected_chunk_ids`，q068 记录为图片覆盖缺口（v2.1 已恢复为 68/68）
- [x] Recall@{1,3,5}、MRR@10、HitRate@5 按维度输出
- [x] 基线报告含完整开关快照与 `config_fingerprint`
- [x] `scripts/query.py` 能输出答案与至少 1 条引用
- [x] `out_of_scope` 题全部拒答
- [x] `RAGState.graph_context` 字段存在且默认为空
- [x] 20 条生成判定中 15 条正确（≥15）
- [x] `uv run pytest -q` 全绿，`ruff check` 零告警