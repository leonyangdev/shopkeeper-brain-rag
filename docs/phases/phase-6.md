# 阶段 6 · Agentic RAG（LangGraph 自修正闭环）

阶段 6 引入本项目第一个真正的「环」：检索结果不达标时回到查询改写重试，重试预算耗尽则拒答。

引入图不是为了画得好看。阶段 2~5 的流程是直线（改写 → 召回 → 融合 → 精排 → 生成），普通函数足够；LangGraph 唯一不可替代的能力是**带条件的回边**，只有到「质量不合格就回头重来、并且必须能证明它不会死循环」这一步，用它才是「因为需要」。

## 1. 交付物

### 编排层 `src/shopkeeper_brain/orchestration/`

| 文件 | 职责 |
|---|---|
| `state.py` | `AgentState`（只放原始类型，可进 Checkpointer）与 `AgentRunContext`（重对象，运行期有效） |
| `contracts.py` | 节点所需能力的协议：`rewrite` / `recall` / `rank` / `stream_generate` 及结果对象 |
| `quality.py` | 确定性上下文质量评估（精排强度 + 查询词项覆盖率）与答案落地重合度 |
| `edges.py` | 唯一的条件路由 `route_after_evaluation`（纯函数） |
| `memory.py` | 进程级 `InMemorySaver` 与 `thread_id` 规范化 |
| `builder.py` | 组装并编译状态图，`answer_enabled` 决定是否包含生成节点 |
| `nodes/` | `rewrite` / `retrieve` / `fuse_and_rerank` / `evaluate_context` / `generate` / `verify_grounding` / `refuse` 七个节点，各自一个文件 |

### 流水线与评测

| 文件 | 改动 |
|---|---|
| `pipeline/rag.py` | 抽出 `recall()` / `rank()` 两个可复用步骤；`enable_self_correction=true` 时改由图执行，**对外接口不变**；新增 `rewrite` / `stream_generate` 作为图节点的能力入口 |
| `query/base.py` · `query/llm_rewriter.py` · `query/prompts.py` | 新增 `rewrite_with_context`（带历史与失败提示的改写），默认实现转调 `rewrite`，既有实现无需改动 |
| `evaluation/retrieval_metrics.py` · `evaluation/report.py` | 每题记录 `llm_calls` / `attempts` / `refused`；报告新增 `self_correction` 一节 |
| `scripts/eval_retrieval.py` | 矩阵新增 H 组（G + 自修正）、`--groups` 只补测新组、汇总表新增「平均LLM」列 |
| `evaluation/dashboard.py` · `api/schemas.py` | 看板新增 J 步骤与 `self_correction` 字段 |
| `frontend/app/page.tsx` | 聊天请求体带上 `thread_id`，多轮记忆才真正生效 |

## 2. 图结构

```
START → rewrite → retrieve → fuse_and_rerank → evaluate_context
              ↑                                        │
              │ 不达标且 attempts-1 < max_retry         ├─ 达标 → generate → verify_grounding → END
              └────────────────────────────────────────┤
                                                        └─ 预算耗尽 → refuse → END
```

三条硬性约束：

1. **环只有一处回边**，且回到 `rewrite` 而不是 `retrieve`。重复同一查询只会拿到同一批结果，白白增加一次延迟与一次 LLM 调用。
2. **`attempts` 与 `max_retry` 都在状态里**，因此路由是纯函数，单测不需要构造配置单例，Checkpointer 也会把「已经重试过几次」冻结下来（进程重启不会忽然又能重试）。
3. **重试上限必达**：`max_retry=2` 时最多 3 轮检索，第 3 轮不合格必走 `refuse`。`refuse` 是路由的兜底分支，不存在「三个条件都不满足」的悬空状态。

## 3. 关键设计决策

### 3.1 状态只放原始类型

`InMemorySaver` 用 pickle 序列化状态。把 `RetrievedChunk`、`Answer` 这类 dataclass 放进状态会告警「反序列化未注册类型，未来版本将直接失败」，换成 Redis/Postgres 后端时更是根本无法持久化。

因此：

- `AgentState`：字符串、数值、布尔、`list[dict]`。可 JSON 化。
- `AgentRunContext`：召回结果、排序结果、上下文切片、答案对象、能力注入。不进入 Checkpointer，`context_schema` 注入。

节点轨迹 `node_log` 用归约器追加并**有界裁剪**（60 条）：带 Checkpointer 时状态会跨轮累加，不设上限的长对话检查点会持续变胖。

### 3.2 质量判据为什么是确定性公式

判断「够不够」的次数等于重试次数加一。若让 LLM 当裁判，自修正的代价直接翻倍，且同一份上下文两次打分可能不同 —— 报告里的「重试率」和「平均 LLM 调用次数」就不可复现。

分数由两部分加权：

```
score = 0.6 × 精排首条分数 + 0.4 × 查询词项覆盖率
```

- 只用精排分数会被分数分布骗过：cross-encoder 对任何输入都会给出一个「相对最高」的分数。
- 只用覆盖率会被长上下文刷高：拼得越长越容易碰巧覆盖。

两个阈值分别卡住单边塌陷：`context_quality_min_strength`（没有一段真正相关）与 `context_quality_min_coverage`（问的型号根本没出现）。

**覆盖率按「单元」而不是按词项算**：中文没有分词器时，滑动二元组会产生 `存怎` 这种跨词边界的伪词项。若把它当独立词项，「G540 内存安装步骤」对问题「G540 内存怎么装」也只能覆盖 2/4，于是每道题都被判为不达标并反复重试。按「连续汉字片段 / 型号串」判定后，片段内有一个二元组命中即算该片段被覆盖。

**精排关闭时不使用分数项**：此时 `score` 是 RRF 量纲（通常 0.01~0.05），当成 0~1 的置信度会让「关闭精排」被误判成「检索质量极差」，每一题都触发重试。这种情况下退化为只看覆盖率，并在原因里说明判据不完整。

### 3.3 重试改写不受 `enable_query_rewrite` 约束

阶段 3 实测「无条件改写」无收益，所以 E 组开关默认关闭。但自修正环里的改写是**按失败原因定向修正**：

- 首轮：仍由 `enable_query_rewrite` 决定是否改写（保持 E 组可回退）。
- 重试轮：必定改写，Prompt 里带上「上一轮为什么不合格」与多轮历史。

如果重试也跳过改写，环就退化成「用同一查询再检索两次」—— 指标不变而延迟翻倍，报告会得出「自修正没用」的错误结论。

### 3.4 拒答节点不调用 LLM

重试耗尽时已经确定资料不足，再让模型解释一遍只会多一次调用与一次幻觉机会。拒答文案固定、`AnswerStatus.REFUSED` 结构化，且把质量评估的原因写进 `refused_reason` —— 拒答分两种：「知识库里确实没有」（对）与「有但没检索到」（缺陷），没有原因就无法区分。

### 3.5 `verify_grounding` 只诊断不重答

答案已经逐段流给用户，流式协议没有「撤回已发送文本」的帧。此时退回去重答会让用户看到前后两套矛盾文本。因此落地校验只计算答案与上下文的词项重合度、低于阈值记 warning，把结论留给阶段 7 的 RAGAS faithfulness。

真正能回退的位置只有「生成之前」，也就是 `evaluate_context` 那道闸门 —— 这是整个设计的边界。

### 3.6 Checkpointer 用 `InMemorySaver`

阶段 6 要验证的是「接通 Checkpointer 后多轮确实受益」，不是持久化选型。内存实现零依赖、可单测；换持久化后端只需改 `memory.get_checkpointer()` 一处，图的定义与节点代码完全不动。

代价必须说清楚：**进程重启后历史丢失**。`thread_id` 为空时生成随机 ID，保证单轮请求（评测、curl）之间不会互相串历史。

## 4. 验收对照

| PLAN 验收项 | 验证方式 |
|---|---|
| 首次检索必然失败时，日志可见重试且 ≤ 2 次 | `tests/unit/test_orchestration.py::test_graph_retries_exactly_max_retry_times_then_refuses`、`test_retry_count_never_exceeds_configuration[0/1/2]`；线上日志按 `node=rewrite` + `attempt` 计数即可看到 |
| 重试 2 次后仍不合格则拒答，不死循环 | 同上（断言 `attempts == max_retry + 1`、`refused is True`）；`test_route_refuses_after_retry_budget_exhausted` |
| `enable_self_correction=false` 后行为与阶段 5 一致 | `test_self_correction_off_keeps_straight_line_behaviour`（断言 `attempts == 1`、改写只调 1 次、连图都没建） |
| 每个节点的输入输出可在日志完整追踪 | `test_graph_records_node_log_for_every_node`；每个节点输出一条 `Agent 节点完成` 日志，含 `node` / `attempt` / `elapsed_ms` / `inputs` / `outputs`，并写入 `node_log` |
| 多轮对话能正确利用上文 | `test_checkpointer_restores_history_across_turns`、`test_isolated_threads_do_not_share_history` |
| 报告同时给出指标变化 + 平均 LLM 调用次数 + P95 延迟 | `report["self_correction"]` 与 `report["latency_ms"]["p95"]`；矩阵汇总表新增「平均LLM」列 |
| `multi_hop` / `out_of_scope` 提升，`single_hop` 退化需说明 | H 组报告的 `metrics.by_dimension`（数据见下一节） |
| 单元测试覆盖条件路由、重试计数、终止条件 | 同名文件共 22 个用例 |

## 5. 实测结果（80 题历史对照）

下表沿用阶段 6 的归档组名。旧 G 报告没有记录图谱策略，不能把两轮的全部差异归给自修正。当前指标看板将本节的 H 标作 J，以区分阶段 5.1 的出处基线 H。比较同为 `provenance` 的 H 和 J 时，Recall@5 从 69.12% 降至 67.65%，下降 1.47 个百分点。

历史报告位于 `data/eval/reports/phase6/`。开发时可用以下命令单独复现自修正组，避免覆盖原报告。

```bash
uv run python scripts/eval_retrieval.py --split dev --matrix \
  --groups H_self_correction --output-dir /tmp/phase6-dev
```

| 指标 | G（阶段 5 图谱） | H（+ 自修正） | Δ |
|---|---:|---:|---:|
| Recall@1 | 0.3358 | 0.3358 | 0 |
| Recall@3 | 0.5588 | 0.5588 | 0 |
| Recall@5 | 0.6985 | 0.6765 | **−2.20 pp** |
| MRR@10 | 0.5577 | 0.5512 | −0.0065 |
| HitRate@5 | 0.7794 | 0.7500 | −2.94 pp |
| `single_hop` Recall@5 | 0.8125 | 0.7500 | −6.25 pp |
| `multi_hop` Recall@5 | 0.4688 | 0.4688 | 0 |
| `exact_code` Recall@5 | 0.7500 | 0.7917 | +4.17 pp |
| 平均延迟 | 2595 ms | 6401 ms | +147% |
| P95 延迟 | 2943 ms | 14784 ms | +402% |

自修正的代价（H 组报告 `self_correction` 字段）：

| 项 | 值 |
|---|---:|
| 平均 LLM 调用次数 | 0.70 |
| 平均检索轮次 | 1.70 |
| 触发重试的题数 | 28 / 80 |
| 拒答题数 | 28 / 80（35%） |

### 结论：这一版自修正没有带来检索收益，且代价显著

必须如实记录，不做美化：

1. **重试从未「救回」任何一题**：28 道题触发重试，28 道题最终拒答 —— 交集完全重合，说明没有一题是靠重试达标的。
2. **改写没有真正改变检索结果**：日志里同一题多轮的 `top_score` 与候选数完全相同（如 `0.2644` / 59 条，三轮一致）。原因是改写只做了同义扩展（`UT58E 万用表 寄修 优利德 售后 付费校准 服务周期 工作日`），而召回的主力是稀疏向量对型号的精确匹配 —— 加词不改变 top-5 的排序。
3. **Recall@5 下降 2.2 pp 的原因**：`RAGState` 记录的是**最后一轮**的排序。重试轮虽然质量分没提高，候选集却有细微变化，最终指标按最后一轮计算，于是比 G 组略差。这是「只保留最后一轮」的实现缺陷，不是自修正的理论上限。
4. **拒答率 35% 说明判据偏严**：G 组能正常回答的题，在 H 组被质量闸门拦掉。默认阈值（0.6 / 0.35 / 0.3）是按文档语义拍的，没有校准。

### 下一步（按优先级）

1. **保留最优轮**：按质量分记住历史最好的一轮，最终排序与指标取该轮，避免「重试反而变差」。
2. **在 dev 划分上校准阈值**：`--split dev` 上扫 `context_quality_threshold × min_strength`，用 dev 定参、test 只跑一次（PLAN §6.3）。当前是在 test 上观察到的 35% 拒答率，直接拿它调参就是数据泄漏。
3. **让改写真正改变检索**：现在的 Prompt 只会补充同义词。可以改为「若上一轮是型号未命中，则从上下文里提取更可能的型号写法；若是语义不匹配，则强制换成说明书用词并禁用同义扩展」，或引入「多查询并行召回」而不是串行替换。

> 说明：阶段 6 的验收标准是「机制正确且可观测」，不是「指标必须上涨」。上面这份负结果是在机制正确（重试 ≤2 次、终止确定、拒答有据、逐节点可追踪）的前提下测出来的，因此它本身就是有效结论 —— 它说明瓶颈在判据校准与改写策略，而不是在图结构。

## 6. 已知限制

1. **历史不跨进程**：`InMemorySaver` 只在当前进程有效，多副本部署时同一会话可能落到不同实例。要跨进程需替换为 Redis/Postgres saver。
2. **落地下限只告警**：`verify_grounding` 不阻断输出，低重合度答案仍会返回给用户，只在日志与 `grounding_score` 里留痕。
3. **质量判据不含语义**：覆盖率会漏掉「同义改写」（问「加内存」而文档写「安装内存条」时靠的是精排分数那一项）。判据是确定性与召回率之间的折中，不是最优解。
4. **拒答率上升是预期行为**：`out_of_scope` 之外，质量评分偏严时正常问题也可能被拒答。上线前应看 `self_correction.refused_rate` 而不是只看召回。