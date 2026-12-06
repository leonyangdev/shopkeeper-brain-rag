"""查询理解输出的清洗。

职责：把 LLM 返回的文本整理成可直接用于检索的单段文本。

在分层中的位置：能力层 query 的纯函数模块。

设计要点：
- **为什么需要清洗而不是直接使用返回文本**：模型常带 Markdown 代码块、
  「改写后：」前缀、引号或多个候选查询。这些内容会进入向量与稀疏词项，
  让检索偏向格式词而不是问题本身。
- **为什么失败时返回空字符串而不是抛错**：调用方据此回退到原始问题。
  清洗是尽力而为的步骤，不应让一次格式异常升级成整条链路失败。
"""

import re

# 常见的前缀：模型喜欢在输出前加「改写后：」「查询：」等标签。
_LABEL_PATTERN = re.compile(
    r"^\s*(?:改写后|改写结果|检索查询|查询|query|rewritten query)\s*[:：]\s*",
    re.IGNORECASE,
)
_CODE_FENCE_PATTERN = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$")


def clean_single_block(
    text: str,
    *,
    max_chars: int = 400,
    first_line_only: bool = True,
) -> str:
    """把模型输出清洗成单段文本。

    Args:
        text: 模型原始输出。
        max_chars: 最大保留字符数。超长输出多半是模型在解释，
            截断比整段丢弃更稳妥。
        first_line_only: 只保留第一行。改写查询用 True（多行通常是
            模型在列多个候选）；HyDE 用 False（段落可能自然换行）。

    Returns:
        清洗后的文本；没有有效内容时返回空字符串。
    """
    if not text or not text.strip():
        return ""

    cleaned = text.strip()
    cleaned = _CODE_FENCE_PATTERN.sub("", cleaned).strip()
    # 多种标签可能叠加，循环去掉。
    while True:
        without_label = _LABEL_PATTERN.sub("", cleaned).strip()
        if without_label == cleaned:
            break
        cleaned = without_label

    # 模型可能返回多个候选，取第一段非空内容；HyDE 则把多行拼回一段。
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return ""
    cleaned = lines[0] if first_line_only else " ".join(lines)

    # 去掉包裹的引号。
    if len(cleaned) >= 2 and cleaned[0] in "\"'“”‘’" and cleaned[-1] in "\"'“”‘’":
        cleaned = cleaned[1:-1].strip()

    return cleaned[:max_chars].strip()
