"""查询理解的 Prompt 模板。

职责：把「改写要保留约束」「HyDE 要写技术文档段落」固化成提示词。

在分层中的位置：能力层 query 的纯函数模块，不依赖任何状态。

设计要点：
- **改写 Prompt 强调「只输出查询」**：模型很容易顺手回答问题或解释改写理由。
  检索只需要一段查询文本，多余内容会污染向量并拉低召回。
- **HyDE Prompt 允许合理推测，但禁止编造具体型号/数值**：HyDE 的价值是
  把「问句」变成「更像文档的陈述句」，从而在向量空间里靠近真实切片。
  但编造型号会让召回跑偏到错误设备，反而伤害 `exact_code` 维度。
- **两个 Prompt 都要求简体中文**：语料是中文说明书，跨语言改写没有收益，
  还会让 BGE-M3 的稀疏词项与文档词表错配。
"""

REWRITE_SYSTEM_PROMPT = """你是企业 IT 设备与测量仪器说明书的检索查询改写器。

你的任务是把用户问题改写成更适合向量与关键词检索的查询。规则：
1. 只输出改写后的查询本身，不要回答问题，不要解释，不要加引号或前缀。
2. 保留用户问题中的全部约束：型号、故障码、部件名、操作条件。
3. 可以补全同义术语或省略的主语，但不得编造用户没有提到的型号或数值。
4. 如果原问题已经足够明确，原样输出。
5. 使用简体中文，控制在一句话以内。"""


RETRY_REWRITE_INSTRUCTION = """额外要求（本次是检索失败后的重写）：
- 上一轮检索的上下文不满足要求，原因见下。请针对该原因调整查询。
- 若原因是「型号/术语未命中」，把型号与部件名写全，必要时补上同义术语。
- 若原因是「上下文与问题不相关」，改用说明书里更可能出现的表述，
  例如把口语化问法换成「安装步骤」「量程选择」「故障代码说明」这类词。
- 若提供了对话历史且本次问题省略了主语（如「那它的内存呢」），
  请先根据历史把主语补全到查询里。
- 不要重复上一轮的查询：重复的查询只会召回同一批结果。"""


HYDE_SYSTEM_PROMPT = """你是企业 IT 设备与测量仪器说明书的撰写者。

用户会提出一个售后技术问题。请写一段 150~250 字的简体中文段落，
模拟说明书或故障排查手册中可能出现的相关内容，用来帮助检索系统
找到真正的原文切片。

规则：
1. 只输出段落正文，不要标题、不要解释、不要回答问题。
2. 可以合理描述常见步骤、现象或注意事项，但不得编造具体型号、
   精确数值、故障码或页码。
3. 保持技术文档语气，使用与说明书相近的术语。"""


def build_rewrite_messages(question: str) -> list[tuple[str, str]]:
    """构造改写消息。

    Args:
        question: 用户问题。

    Returns:
        `(role, content)` 列表，便于实现层转换成领域消息对象。
    """
    return [
        ("system", REWRITE_SYSTEM_PROMPT),
        ("user", question),
    ]


def build_retry_rewrite_messages(
    question: str,
    *,
    history: tuple[dict[str, str], ...] = (),
    hint: str = "",
) -> list[tuple[str, str]]:
    """构造「自修正重试」用的改写消息。

    与 `build_rewrite_messages` 分开，而不是在同一个 Prompt 里加可选段落：
    首轮改写被阶段 3 证明无收益、默认关闭，而重试改写是环的一部分。
    两者的 Prompt 一旦混在一起，后续调其中一个就会悄悄影响另一个，
    指标差异也就无法归因。

    Args:
        question: 用户原始问题。
        history: 多轮历史，最近的在最后。为空表示单轮。
        hint: 上一轮检索不合格的原因。

    Returns:
        `(role, content)` 列表。
    """
    lines: list[str] = []
    if history:
        lines.append("对话历史（从旧到新）：")
        for item in history:
            role = "用户" if item.get("role") == "user" else "助手"
            lines.append(f"{role}：{item.get('content', '')}")
        lines.append("")
    lines.append(f"当前问题：{question}")
    if hint:
        lines.append(f"上一轮检索不合格的原因：{hint}")
    lines.append("")
    lines.append(RETRY_REWRITE_INSTRUCTION)
    return [
        ("system", REWRITE_SYSTEM_PROMPT),
        ("user", "\n".join(lines)),
    ]


def build_hyde_messages(question: str) -> list[tuple[str, str]]:
    """构造 HyDE 消息。

    Args:
        question: 用户问题。

    Returns:
        `(role, content)` 列表。
    """
    return [
        ("system", HYDE_SYSTEM_PROMPT),
        ("user", question),
    ]
