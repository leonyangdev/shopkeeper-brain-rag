"""解析策略实现：按文字层情况路由到具体解析器。

职责：判断一份 PDF 该走 PyMuPDF 还是 OCR，并统一落盘人工可读的 Markdown。

在分层中的位置：能力层 parsing 的具体实现，实现 `BaseDocumentParser` 契约。

设计要点：
- **路由只看文字层，不看文件名**：文件名可以随意改，文字层是 PDF 的客观属性。
  用文件名规则（如「UT 开头就走 OCR」）会在新增语料时失效。
- **文字层解析为空时二次兜底 OCR**：探测器判定有文字层，但 PyMuPDF 实际抽出
  0 字符，说明该 PDF 的文字层不可用（常见于字体未嵌入或加密）。此时不兜底
  就会静默丢文档；兜底一次只多花几秒，换来的是「不会漏语料」。
- **人工可读 Markdown 由策略层统一写**：具体解析器只负责缓存（重建索引需要
  结构化数据），策略层负责写给人看的 `data/parsed/*.md`。这样 OCR 与文字层
  两条路径的旁路产物行为完全一致。
"""

from pathlib import Path

from shopkeeper_brain.core.document import ParsedDocument
from shopkeeper_brain.exceptions import ParsingError
from shopkeeper_brain.parsing.base import (
    BaseDocumentParser,
    BaseParser,
    TextLayerReport,
)
from shopkeeper_brain.parsing.parsed_cache import ParsedCache
from shopkeeper_brain.parsing.text_layer_detector import TextLayerDetector
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class AutoDocumentParser(BaseDocumentParser):
    """按策略在文字层解析与 OCR 之间路由。"""

    def __init__(
        self,
        detector: TextLayerDetector,
        text_parser: BaseParser,
        ocr_parser: BaseParser,
        cache: ParsedCache,
        *,
        strategy: str = "auto",
        allow_ocr: bool = True,
    ) -> None:
        """初始化。

        Args:
            detector: 文字层探测器。
            text_parser: 文字层解析器。
            ocr_parser: OCR 解析器。
            cache: 解析产物缓存，用于写人工可读 Markdown。
            strategy: `auto` 按文字层路由；`text_layer` 强制文字层；
                `ocr` 强制 OCR。配置项见 `PARSER_STRATEGY`。
            allow_ocr: 是否允许使用 OCR。为 False 时扫描件会被跳过，
                用于「只想快速重建文字层部分」的场景。
        """
        self._detector = detector
        self._text_parser = text_parser
        self._ocr_parser = ocr_parser
        self._cache = cache
        self._strategy = strategy
        self._allow_ocr = allow_ocr

    def inspect(self, pdf_path: Path) -> TextLayerReport:
        """探测文字层，供流水线计算内容哈希与文档 ID。"""
        return self._detector.inspect(pdf_path)

    def parse(
        self,
        pdf_path: Path,
        *,
        report: TextLayerReport | None = None,
    ) -> ParsedDocument:
        """解析一份 PDF。

        Args:
            pdf_path: PDF 路径。
            report: 已探测结果。传入可避免重复打开 PDF。

        Returns:
            解析产物。

        Raises:
            ParsingError: 解析失败或需要 OCR 但 OCR 被禁用。
        """
        layer_report = report or self._detector.inspect(pdf_path)
        document: ParsedDocument | None = None

        if self._strategy == "ocr":
            document = self._parse_with_ocr(pdf_path)
        elif self._strategy == "text_layer":
            document = self._text_parser.parse(pdf_path)
        else:
            if layer_report.has_text_layer:
                document = self._text_parser.parse(pdf_path)
                # 探测器说有文字层，实际却抽不到字：说明文字层不可用，
                # 再用 OCR 兜底一次，避免整份文档被静默丢弃。
                if document.is_empty and self._allow_ocr:
                    logger.warning(
                        "文字层解析为空，改用 OCR 重试",
                        file=pdf_path.name,
                        detected_chars=layer_report.char_count,
                    )
                    document = self._parse_with_ocr(pdf_path)
            else:
                document = self._parse_with_ocr(pdf_path)

        if document is None:
            raise ParsingError(f"无法解析：{pdf_path.name}")

        self._cache.write_markdown(document)
        logger.info(
            "解析完成",
            file=pdf_path.name,
            method=str(document.parse_method),
            pages=document.page_count,
            chars=document.char_count,
            status=str(document.parse_status),
        )
        return document

    def _parse_with_ocr(self, pdf_path: Path) -> ParsedDocument:
        """走 OCR 路径，必要时报出可执行的配置错误。"""
        if not self._allow_ocr:
            raise ParsingError(
                f"{pdf_path.name} 需要 OCR，但 OCR 已被禁用（OCR_ENABLED=false）。"
            )
        return self._ocr_parser.parse(pdf_path)
