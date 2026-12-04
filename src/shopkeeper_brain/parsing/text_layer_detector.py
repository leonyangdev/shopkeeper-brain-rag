"""文字层探测器。

职责：判断一份 PDF 是否带可提取的文字层，供策略层决定解析路径。

在分层中的位置：能力层 parsing 的辅助模块。

设计要点：
- **判定口径必须与文档 ID 算法完全一致**：`utils/hashing.py` 里的
  `looks_scanned` 用「各页去首尾空白后的字符总数 < 100」判定扫描件，
  文档 ID 也据此选择「按内容分组」还是「按字节分组」。如果探测器用另一套
  口径，会出现「探测认为有文字层、走了 PyMuPDF 路径，但 doc_id 却按扫描件
  分支生成」的矛盾，评测集 ID 直接失配。因此这里直接复用同一组函数，
  而不是重写一份判定。
- **为什么保留逐页文本**：探测过程已经打开了 PDF 并逐页提取，把结果带出去
  可以让流水线直接计算 `content_hash` 与 doc_id，避免同一份文件被解析两次。
  但要注意：这份文本是「原始提取结果」，不是最终解析产物 —— 扫描件走 OCR 后，
  最终入库的文本以 OCR 结果为准。
"""

from pathlib import Path

import pymupdf

from shopkeeper_brain.exceptions import ParsingError
from shopkeeper_brain.parsing.base import TextLayerReport
from shopkeeper_brain.utils.hashing import (
    SCANNED_DOCUMENT_CHAR_THRESHOLD,
    total_stripped_chars,
)


class TextLayerDetector:
    """打开 PDF 并统计文字层情况。"""

    def __init__(
        self,
        char_threshold: int = SCANNED_DOCUMENT_CHAR_THRESHOLD,
    ) -> None:
        """初始化探测器。

        Args:
            char_threshold: 判定扫描件的字符阈值。默认值与文档 ID 算法一致，
                一般不应修改；保留参数是为了单测能构造边界场景。
        """
        self._char_threshold = char_threshold

    def inspect(self, pdf_path: Path) -> TextLayerReport:
        """探测文字层。

        Args:
            pdf_path: PDF 路径。

        Returns:
            探测结果。

        Raises:
            ParsingError: 文件无法打开（损坏、加密或不是 PDF）。
        """
        try:
            with pymupdf.open(pdf_path) as document:
                # sort=False 是硬性要求：改成 True 会改变文本顺序，
                # 进而改变内容哈希与 doc_id，评测集的 expected_doc_ids 全部失配。
                page_texts = tuple(page.get_text(sort=False) for page in document)
        except Exception as error:  # pymupdf 的异常类型随版本变化，统一包装
            raise ParsingError(f"无法打开 PDF：{pdf_path.name}（{error}）") from error

        char_count = total_stripped_chars(page_texts)
        empty_pages = tuple(
            index + 1 for index, text in enumerate(page_texts) if not text.strip()
        )
        # 阈值默认取哈希模块的常量，保证与 doc_id 分支严格一致。
        # 不用 looks_scanned 而直接比较，是为了让构造参数真正生效（单测会覆盖边界）。
        has_text_layer = char_count >= self._char_threshold

        return TextLayerReport(
            page_texts=page_texts,
            page_count=len(page_texts),
            char_count=char_count,
            empty_page_numbers=empty_pages,
            has_text_layer=has_text_layer,
        )
