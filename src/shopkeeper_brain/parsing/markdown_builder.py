"""Markdown 组装器。

职责：把逐页的版式行（文本 + 可选字号/加粗）拼成 Markdown，并记录每页起点。

在分层中的位置：解析层内部工具，被 PyMuPDF 解析器与 OCR 解析器共用。

设计要点：
- **为什么解析产物是 Markdown 而不是纯文本**：标题层级是后续切分的骨架。
  用 `#` 标记标题后，切分器可以只解析标准 Markdown 语法还原 heading_path，
  不必让切分器反过来依赖解析器的内部结构。
- **为什么页码通过偏移记录而不是插入分隔符**：如果在正文里插 `\f` 或
  `<!-- page 3 -->`，这些字符会进入向量化文本，污染语义；而且用户看到的
  引用片段里会混入标记。记录每页在 Markdown 中的字符起点，切分后二分查找
  即可得到页码，正文保持干净。
- **空页也记录偏移**：空页的起点与下一页相同。切分器不会产出空 chunk，
  因此空页永远不会成为引用来源，这正是期望行为。
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from shopkeeper_brain.parsing.heading_detector import infer_heading_level

# 字号按 0.1 取整后再统计。PDF 里同一级标题的字号常常是 14.000001 与
# 13.999998 这种浮点误差，不取整会把它们当成不同字号，众数统计失效。
_FONT_SIZE_PRECISION = 1


@dataclass(frozen=True)
class LayoutLine:
    """解析器抽取出的一行版式信息。

    Args:
        text: 行文本。
        font_size: 该行最大字号。OCR 无法提供时为 None。
        bold: 该行是否包含加粗字体。
        heading_level: 解析器已确定的标题层级（1~6）。为 None 时由
            `infer_heading_level` 根据字号与编号推断。MinerU 这类输出
            原生 Markdown 的引擎可以直接沿用它的 `#` 层级，避免把
            「产品简介」这种无编号标题误判为正文。
    """

    text: str
    font_size: float | None = None
    bold: bool = False
    heading_level: int | None = None


def estimate_body_font_size(
    pages: Iterable[Sequence[LayoutLine]],
) -> float | None:
    """估计正文字号。

    用「按字符数加权的众数」而不是平均值：手册中出现最多的字号就是正文，
    标题即使字号很大，字符数也只占极小比例，不会影响结果。平均值则会被
    少数大字号标题拉高，导致后续标题判定阈值全部偏移。

    Args:
        pages: 逐页的版式行。

    Returns:
        正文字号；全部行都没有字号信息（OCR 路径）时返回 None。
    """
    weights: dict[float, int] = {}
    for lines in pages:
        for line in lines:
            if line.font_size is None:
                continue
            key = round(line.font_size, _FONT_SIZE_PRECISION)
            weights[key] = weights.get(key, 0) + len(line.text)
    if not weights:
        return None
    return max(weights, key=weights.__getitem__)


class MarkdownBuilder:
    """逐页接收版式行，产出 Markdown 与页偏移表。

    使用方式：每页开始前调用一次 `start_page()`，随后按阅读顺序调用
    `add_line()`，最后调用 `build()`。
    """

    def __init__(self, body_font_size: float | None = None) -> None:
        self._body_font_size = body_font_size
        self._parts: list[str] = []
        self._length = 0
        self._page_offsets: list[int] = []

    def start_page(self) -> None:
        """标记新一页开始，记录当前 Markdown 长度作为该页起点。"""
        self._page_offsets.append(self._length)

    def add_line(self, line: LayoutLine) -> None:
        """追加一行。

        空行被丢弃：OCR 与 PDF 提取都会产生大量空白行，保留只会让切分器
        在空白处浪费 chunk 配额。
        """
        text = line.text.strip()
        if not text:
            return
        if line.heading_level is not None:
            # 解析器已给出确定层级时直接采用，不再用字号/编号猜测。
            # 这条路径只影响 MinerU（它输出原生 Markdown 标题），
            # PyMuPDF 与 RapidOCR 不设置该字段，行为与以前一致。
            level = max(1, min(line.heading_level, 6))
        else:
            level = infer_heading_level(
                text,
                font_size=line.font_size,
                body_font_size=self._body_font_size,
                bold=line.bold,
            )
        rendered = f"{'#' * level} {text}" if level else text
        self._parts.append(rendered)
        self._parts.append("\n")
        # 行尾换行也计入长度，保证偏移与最终 Markdown 严格一致。
        self._length += len(rendered) + 1

    def build(self) -> tuple[str, tuple[int, ...]]:
        """产出 Markdown 与页偏移表。

        Returns:
            `(markdown, page_offsets)`。刻意不做 `strip()` —— 去首尾空白
            会让已记录的偏移整体左移，页码映射随之错位。
        """
        return "".join(self._parts), tuple(self._page_offsets)
