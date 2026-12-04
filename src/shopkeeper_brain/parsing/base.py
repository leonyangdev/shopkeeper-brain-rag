"""解析器抽象契约。

职责：定义「PDF → ParsedDocument」的接口，让编排层只依赖抽象。

在分层中的位置：能力层 parsing 的抽象部分。

设计要点：
- **为什么区分 `BaseParser` 与 `BaseDocumentParser`**：
  `BaseParser` 是单一路径解析器（PyMuPDF / MinerU / RapidOCR 各实现一个），
  它假定自己就该处理这份文件；`BaseDocumentParser` 是策略层，负责判断
  「这份文件该走哪条路径」。流水线只依赖后者，因此增加一种 OCR 引擎时，
  流水线代码不需要任何修改。
- **为什么 `parse` 只接收路径**：解析器需要 PDF 字节（哈希）与逐页渲染，
  接收路径最简单直接。让解析器自己读文件而不是接收 bytes，是为了避免
  「大文件在内存里同时存在两份」——42 万字符的语料虽小，但这个习惯在
  真实文档系统里很重要。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from shopkeeper_brain.core.document import ParsedDocument
from shopkeeper_brain.core.enums import ParseMethod


@dataclass(frozen=True)
class TextLayerReport:
    """文字层探测结果。

    放在抽象契约里而不是探测器模块里，是因为流水线需要在「不引用具体探测器」
    的前提下拿到探测结果，并把它传给解析策略避免重复打开 PDF。

    Args:
        page_texts: 逐页原始提取文本（`sort=False`，与文档 ID 算法口径一致）。
        page_count: 页数。
        char_count: 各页去首尾空白后的字符总数。
        empty_page_numbers: 没有提取到任何文字的页码（从 1 开始）。
        has_text_layer: 是否具备可用文字层。
    """

    page_texts: tuple[str, ...]
    page_count: int
    char_count: int
    empty_page_numbers: tuple[int, ...]
    has_text_layer: bool


class BaseParser(ABC):
    """单一路径解析器契约。"""

    @property
    @abstractmethod
    def method(self) -> ParseMethod:
        """本解析器产出的解析方式标记，写入文档元数据。"""

    @abstractmethod
    def parse(self, pdf_path: Path) -> ParsedDocument:
        """解析一份 PDF。

        Args:
            pdf_path: PDF 文件路径。

        Returns:
            解析产物。即使一页文字都没抽到，也必须返回 `char_count=0` 的
            结果而不是抛异常 —— 「解析成功但内容为空」与「解析器崩溃」是
            两种完全不同的情况，前者应由上层决定是否改用 OCR。

        Raises:
            ParsingError: 文件损坏、OCR 引擎崩溃等无法继续的情况。
        """


class BaseDocumentParser(ABC):
    """文档解析策略契约。

    实现类负责决定每份 PDF 走文字层提取还是 OCR，并统一缓存解析产物。
    """

    @abstractmethod
    def inspect(self, pdf_path: Path) -> TextLayerReport:
        """探测文字层。

        流水线需要逐页原始文本计算内容哈希与文档 ID。把探测放到契约里，
        流水线就不必直接依赖具体探测器实现。

        Args:
            pdf_path: PDF 路径。

        Returns:
            探测结果。

        Raises:
            ParsingError: 文件无法打开。
        """

    @abstractmethod
    def parse(
        self,
        pdf_path: Path,
        *,
        report: TextLayerReport | None = None,
    ) -> ParsedDocument:
        """按策略解析一份 PDF。

        Args:
            pdf_path: PDF 路径。
            report: 已探测的文字层结果。传入可避免重复打开 PDF；
                省略时实现类自行探测。

        Returns:
            解析产物。

        Raises:
            ParsingError: 所有可用解析路径都失败。
        """
