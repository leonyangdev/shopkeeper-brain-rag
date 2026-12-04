"""PyMuPDF 文字层解析器。

职责：把带文字层的 PDF 解析成 Markdown + 逐页文本 + 页偏移。

在分层中的位置：能力层 parsing 的具体实现，实现 `BaseParser` 契约。

设计要点：
- **为什么不用 `page.get_text()` 直接拼文本**：那样会丢掉字号与加粗信息，
  而手册的章节标题恰恰没有稳定的标题标记，只能靠版式推断。用
  `get_text("dict")` 能拿到 span 级字体信息，据此识别标题层级。
- **为什么标题识别有大量启发式规则**：PDF 没有「这是标题」的语义标记。
  厂商手册的结构信号按可靠性排序是：编号（3.2）> 字号 > 加粗。识别不完美
  是可接受的 —— 标题只影响 `heading_path` 与切分边界，不影响正文是否入库；
  而正文必须完整，所以所有行都会保留，不会因为「不是标题」被丢弃。
- **为什么输出 Markdown 而不输出结构化块**：Markdown 是解析层与切分层之间的
  稳定契约，切分器不需要知道 PyMuPDF 的存在。OCR 解析器也产出同样的格式，
  两条路径在切分层完全等价。
"""

from pathlib import Path

import pymupdf

from shopkeeper_brain.core.document import ParsedDocument, ParsedPage
from shopkeeper_brain.core.enums import ParseMethod, ParseStatus
from shopkeeper_brain.exceptions import ParsingError
from shopkeeper_brain.parsing.base import BaseParser
from shopkeeper_brain.parsing.markdown_builder import (
    LayoutLine,
    MarkdownBuilder,
    estimate_body_font_size,
)
from shopkeeper_brain.utils.hashing import file_hash


class PymupdfParser(BaseParser):
    """基于 PyMuPDF 的文字层解析器。"""

    @property
    def method(self) -> ParseMethod:
        return ParseMethod.PYMUPDF

    def parse(self, pdf_path: Path) -> ParsedDocument:
        """解析带文字层的 PDF。

        Args:
            pdf_path: PDF 路径。

        Returns:
            解析产物。`pages` 中的文本用 `sort=False` 提取，与文档 ID 算法
            口径一致；`markdown` 则额外包含标题标记。

        Raises:
            ParsingError: 文件无法打开。
        """
        pdf_bytes = pdf_path.read_bytes()
        try:
            with pymupdf.open(pdf_path) as document:
                page_texts = tuple(page.get_text(sort=False) for page in document)
                page_layouts = tuple(self._extract_layout(page) for page in document)
        except Exception as error:  # PyMuPDF 异常类型随版本变化，统一包装
            raise ParsingError(
                f"PyMuPDF 解析失败：{pdf_path.name}（{error}）"
            ) from error

        # 先估计正文字号，再逐行判定标题。必须两遍扫描：标题判定需要
        # 知道「正常字号是多少」，而正文字号要统计完全部页才能可靠。
        body_font_size = estimate_body_font_size(page_layouts)

        builder = MarkdownBuilder(body_font_size)
        for lines in page_layouts:
            builder.start_page()
            for line in lines:
                builder.add_line(line)
        markdown, page_offsets = builder.build()

        char_count = sum(len(text.strip()) for text in page_texts)
        empty_pages = [text for text in page_texts if not text.strip()]
        if char_count == 0:
            status = ParseStatus.FAILED
        elif empty_pages:
            # 部分页是纯图片（如整页插图），文字仍可用但质量不一致，标记出来。
            status = ParseStatus.PARTIAL
        else:
            status = ParseStatus.SUCCESS

        return ParsedDocument(
            file_name=pdf_path.name,
            file_hash=file_hash(pdf_bytes),
            pages=tuple(
                ParsedPage(page_no=index + 1, text=text)
                for index, text in enumerate(page_texts)
            ),
            markdown=markdown,
            page_offsets=page_offsets,
            parse_method=self.method,
            parse_status=status,
            char_count=char_count,
        )

    @staticmethod
    def _extract_layout(page: pymupdf.Page) -> tuple[LayoutLine, ...]:
        """把一页拆成带字号与加粗信息的行。

        只看文本块（`type == 0`），图片块没有文字可提取。块内已经按行分组，
        因此不需要自己按 y 坐标聚类。

        Args:
            page: PyMuPDF 页面对象。

        Returns:
            按阅读顺序排列的行。
        """
        lines: list[LayoutLine] = []
        page_dict = page.get_text("dict", sort=False)
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = [
                    span
                    for span in line.get("spans", [])
                    if span.get("text", "").strip()
                ]
                if not spans:
                    continue
                text = "".join(span["text"] for span in spans)
                font_size = max(float(span["size"]) for span in spans)
                # PyMuPDF 的 flags 第 5 位（16）表示 bold；部分字体名也直接带 Bold。
                # 两个信号都看，是因为不同 PDF 生成器只提供其中之一。
                bold = any(
                    "Bold" in span.get("font", "") or bool(span.get("flags", 0) & 16)
                    for span in spans
                )
                lines.append(LayoutLine(text=text, font_size=font_size, bold=bold))
        return tuple(lines)
