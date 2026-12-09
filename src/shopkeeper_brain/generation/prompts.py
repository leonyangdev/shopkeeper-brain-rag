"""Prompt 模板集中管理。

职责：把「答案必须带引用、无依据必须拒答」这两条硬约束固化成可复用的
系统提示词与用户消息构造逻辑。

在分层中的位置：能力层 generation 的纯函数模块，不依赖任何状态。

设计要点：
- **为什么拒答用固定标记而不是靠语义判断**：LLM 拒绝作答时措辞千变万化
  （「资料中没有提到」「无法确定」「建议咨询厂家」），用关键词匹配既漏又误。
  要求模型在拒答时只输出一个固定标记，程序就能 100% 可靠地识别拒答，
  从而把拒答率变成可统计指标。用户看到的仍是正常中文说明。
- **为什么上下文要带文件名与页码**：引用必须能回溯到原文。只给编号时，
  LLM 可能把多个来源的内容混在一起却标同一个编号；带上文件名和页码后，
  模型更容易把「某个具体事实」和「它来自哪一页」对齐。
- **为什么强调「不得使用参考资料以外的知识」**：这是防幻觉的第一道闸门。
  模型对常见设备有先验知识，不明确禁止时会用先验补全缺失步骤，
  而这类答案看起来比「资料不足」更专业，反而更难被发现。
"""

from shopkeeper_brain.core.retrieval import RetrievedChunk

# 拒答标记。模型看到资料不足时只输出它，程序据此设置 AnswerStatus.REFUSED。
REFUSAL_MARKER = "INSUFFICIENT_EVIDENCE"

# 面向用户的拒答文案。不用把内部标记直接展示给用户。
REFUSAL_ANSWER = "根据现有资料无法回答这个问题。建议补充相关型号的说明书后重试。"

SYSTEM_PROMPT = """你是企业 IT 设备与测量仪器的售后技术支持助手。

请严格遵守以下规则：
1. 只能依据用户消息中【参考资料】的内容回答，不得使用参考资料以外的知识。
2. 每一个事实性陈述后必须标注来源编号，格式为 [1]、[2]，编号必须来自参考资料。
3. 如果参考资料没有提供足够依据，只输出：INSUFFICIENT_EVIDENCE
   不要输出任何解释、猜测或补充说明。
4. 不要编造型号、数值、步骤或页码。资料中未写明的内容，一律视为没有依据。
5. 回答使用简体中文，先给结论，再给必要步骤。保持简洁。
6. 参考资料里可能混有与问题无关的段落。请只使用与问题相关的部分；
   只要有一条资料足以回答问题，就必须作答，不要因为其他段落无关而拒答。
7. 部分参考资料附带「关系链」。关系链用于组织多跳推理，但链上的事实
   仍必须能在该条参考资料或其它参考资料中找到依据；不要仅凭关系链
   补全资料中未写明的信息。
8. 参考资料中的型号必须与问题所问的型号对应。如果所有资料都只提到功能
   相似的其它型号（例如问 UT120D，资料里只有 UT120C），视为没有依据，
   按规则 3 拒答；不要用相邻型号的说明代替。
9. 只复述参考资料明确写出的内容。不要补充资料未出现的步骤、效果、原因
   或程度词（如「快速」「更稳定」「系统将自动…」）。结论句同样必须带
   来源编号，没有编号的句子一律视为无依据，不要写。"""


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """把召回切片渲染成带编号的参考资料块。

    Args:
        chunks: 按相关性排序的候选切片。编号从 1 开始，顺序即引用编号。

    Returns:
        可直接拼进用户消息的文本。空列表返回空字符串。
    """
    if not chunks:
        return ""
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.metadata
        location = f"文件：{metadata.file_name or '未知文件'}"
        if metadata.page_no:
            location += f" | 第 {metadata.page_no} 页"
        if metadata.heading_path:
            location += f" | 标题：{metadata.heading_path}"
        block = f"[{index}] {location}\n内容：\n{chunk.text.strip()}"
        if chunk.graph_paths:
            # 关系链只在图谱召回或增强命中时出现。放在内容之后而不是
            # 塞进正文，是为了让模型能区分「原文」与「推断路径」。
            chains = "\n".join(f"- {path.as_readable()}" for path in chunk.graph_paths)
            block += f"\n关系链：\n{chains}"
        blocks.append(block)
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """构造用户消息。

    Args:
        question: 用户原始问题。
        chunks: 检索到的参考资料。

    Returns:
        包含问题与编号上下文的用户消息。
    """
    context = build_context_block(chunks)
    if not context:
        # 没有上下文时不伪造空参考块，直接让模型看到「无资料」事实。
        return f"【问题】\n{question}\n\n【参考资料】\n（无）"
    return f"【问题】\n{question}\n\n【参考资料】\n{context}"
