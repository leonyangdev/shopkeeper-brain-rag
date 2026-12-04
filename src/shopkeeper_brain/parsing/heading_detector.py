"""标题层级识别。

职责：从一行文本（可选带字号/加粗信息）判断它是不是标题、是第几级标题。

在分层中的位置：解析层的内部工具，被 PyMuPDF 解析器与 OCR 解析器共用。

设计要点：
- **为什么两种解析器要共用一套判定**：有文字层的 PDF 能拿到字号与加粗信息，
  扫描件只能拿到 OCR 文本。如果两套规则各写一份，同一份手册换解析方式后
  切片元数据会完全不同，评测时分不清「检索变差」是内容问题还是结构问题。
  共用一套「编号优先、字号辅助」的规则，至少保证编号型标题在两条路径上一致。
- **为什么编号规则优先于字号**：手册里正文字号经常和标题一样大（厂商用加粗
  或颜色区分，而颜色信息不可靠）。`3.2 硬件安装` 这种编号是结构最可靠的信号。
- **为什么长句直接排除**：标题几乎不会超过 60 字。若不设上限，一段以
  「2023 年 3 月...」开头的正文会被当成一级标题，切出的 heading_path 全是噪音。
"""

import re

# 一级章节：「第3章」「第三章」「第 3 篇」
_CHAPTER_PATTERN = re.compile(r"^第[一二三四五六七八九十百零〇\d]+\s*[章篇部]")
# 二级章节：「第3节」
_SECTION_PATTERN = re.compile(r"^第[一二三四五六七八九十百零〇\d]+\s*节")
# 中文编号条目：「一、概述」。OCR 结果里这种标题没有字号信息，只能靠编号识别。
_CHINESE_ITEM_PATTERN = re.compile(r"^[一二三四五六七八九十]+\s*、")
# 中文括号条目：「（一）安装步骤」
_CHINESE_SUBITEM_PATTERN = re.compile(r"^[（(][一二三四五六七八九十]+[）)]")
# 阿拉伯数字编号：「3.2 硬件安装」「1.1.1 内存条」。允许 1~4 级。
_NUMBERED_PATTERN = re.compile(r"^(\d+(?:\.\d+){0,3})[\s、.．:：]+(\S.*)$")

# 标题最长字符数。超过即按正文处理，见模块 docstring 的说明。
MAX_HEADING_CHARS = 60

# 正文句子常见的结尾标点。标题通常不带句号，带句号的短行更可能是正文。
_SENTENCE_ENDINGS = ("。", "；", "，", ";", ",")


def infer_heading_level(
    text: str,
    *,
    font_size: float | None = None,
    body_font_size: float | None = None,
    bold: bool = False,
) -> int | None:
    """判断一行文本的标题层级。

    Args:
        text: 行文本（已去掉首尾空白）。
        font_size: 该行最大字号。OCR 路径为 None。
        body_font_size: 全文正文字号（按字符数加权后的众数）。OCR 路径为 None。
        bold: 该行是否全部或部分加粗。

    Returns:
        标题层级（1~6）；不是标题返回 None。
    """
    stripped = text.strip()
    if not stripped or len(stripped) > MAX_HEADING_CHARS:
        return None

    # ── 编号规则：结构最可靠，优先判定 ──
    if _CHAPTER_PATTERN.match(stripped):
        return 1
    if _SECTION_PATTERN.match(stripped):
        return 2
    if _CHINESE_ITEM_PATTERN.match(stripped):
        return 1
    if _CHINESE_SUBITEM_PATTERN.match(stripped):
        return 2

    numbered = _NUMBERED_PATTERN.match(stripped)
    if numbered:
        number, rest = numbered.group(1), numbered.group(2)
        # 编号后必须还有实际标题文字，且整行不像正文句子。
        # 「3.2 硬件安装」是标题，「3.2 所示，打开底盖。」是正文。
        if len(rest.strip()) >= 2 and not stripped.endswith(_SENTENCE_ENDINGS):
            return min(number.count(".") + 1, 6)

    # ── 字号规则：仅对能拿到版式信息的解析器生效 ──
    if body_font_size and font_size and body_font_size > 0:
        ratio = font_size / body_font_size
        if len(stripped) <= 40 and not stripped.endswith(_SENTENCE_ENDINGS):
            if ratio >= 1.25:
                return 1
            if ratio >= 1.1:
                return 2

    # ── 加粗兜底：手册里大量「加粗小标题」既无编号也无明显字号差 ──
    if bold and len(stripped) <= 40 and not stripped.endswith(_SENTENCE_ENDINGS):
        return 3

    return None


def heading_path_of(stack: tuple[tuple[int, str], ...]) -> str:
    """把标题栈渲染成 `第3章 > 3.2 硬件安装 > 内存` 形式的路径。

    Args:
        stack: 由 `(level, title)` 组成的标题栈，层级递增。

    Returns:
        以 ` > ` 连接的路径；空栈返回空字符串。
    """
    return " > ".join(title for _, title in stack)
