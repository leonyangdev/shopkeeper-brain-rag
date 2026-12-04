"""RapidOCR 解析器（扫描件兜底方案）。

职责：对没有文字层的 PDF 逐页渲染成图片，用 RapidOCR 识别文字，产出与
      PyMuPDF 解析器等价的 Markdown + 页码结构。

在分层中的位置：能力层 parsing 的具体实现，实现 `BaseParser` 契约。

设计要点：
- **为什么选 RapidOCR 作为默认 OCR 引擎**：它基于 onnxruntime，模型随包分发，
  纯 CPU 可跑，不需要下载权重，也不需要 GPU。MinerU 的表格识别能力更强，
  但依赖重、模型大，在「先把 8 份扫描件稳定入库」这个目标上属于过度引入。
  两者都实现同一契约，切换只改配置。
- **为什么按页 OCR 而不是整份文档一次性识别**：页码是引用溯源的核心字段。
  逐页渲染天然保留页边界，后续 `page_no` 不需要任何猜测。
- **为什么按 y 坐标聚类成行**：OCR 引擎返回的文本框顺序不保证是阅读顺序。
  同一行的多个文本框（左栏、右栏）需要按 x 排序后拼接，否则一句话会被
  拆成互不相邻的两段，向量化后语义完全错乱。
- **已知局限**：双栏排版按「同一水平带内左右拼接」处理，不完全等于人眼
  先读完左栏再读右栏。本项目语料以单栏手册为主，接受这一取舍；若后续
  出现大量双栏文档，应换用带版面分析的引擎（MinerU）。
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf

from shopkeeper_brain.core.document import ParsedDocument, ParsedPage
from shopkeeper_brain.core.enums import ParseMethod, ParseStatus
from shopkeeper_brain.exceptions import ParsingError
from shopkeeper_brain.parsing.base import BaseParser
from shopkeeper_brain.parsing.markdown_builder import LayoutLine, MarkdownBuilder
from shopkeeper_brain.parsing.parsed_cache import ParsedCache
from shopkeeper_brain.utils.hashing import file_hash
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 同一行文本框的 y 坐标容差（像素）。200 DPI 下正文行高约 20~30 像素，
# 容差取 12 能容忍轻微倾斜，又不会把相邻两行并成一行。
_ROW_TOLERANCE_PX = 12.0


@dataclass(frozen=True)
class _OcrEntry:
    """一个 OCR 文本框。"""

    text: str
    center_y: float
    left_x: float


class RapidOcrParser(BaseParser):
    """基于 RapidOCR 的扫描件解析器。"""

    ENGINE_NAME = "rapidocr"

    def __init__(
        self,
        cache: ParsedCache,
        dpi: int = 200,
        min_confidence: float = 0.5,
    ) -> None:
        """初始化。

        Args:
            cache: 解析缓存，用于避免重复 OCR。
            dpi: 页面渲染分辨率。低于 150 小字识别率明显下降；高于 300
                收益递减且耗时翻倍。
            min_confidence: 识别置信度下限，低于该值的文本框丢弃。
        """
        self._cache = cache
        self._dpi = dpi
        self._min_confidence = min_confidence
        self._engine: object | None = None

    @property
    def method(self) -> ParseMethod:
        return ParseMethod.RAPIDOCR

    def _get_engine(self) -> object:
        """延迟加载 OCR 引擎。

        放到首次解析时加载而不是 `__init__`，是为了让「只索引文字层 PDF」
        的场景完全不付出 OCR 引擎的初始化成本；单测也可以在不装引擎时
        导入本模块。
        """
        if self._engine is None:
            # 延迟导入：rapidocr 会连带加载 onnxruntime，导入耗时可达数百毫秒。
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def parse(self, pdf_path: Path) -> ParsedDocument:
        """解析扫描件。

        Args:
            pdf_path: PDF 路径。

        Returns:
            解析产物。无缓存时执行 OCR 并写入缓存。

        Raises:
            ParsingError: 文件无法打开或 OCR 引擎初始化失败。
        """
        pdf_bytes = pdf_path.read_bytes()
        digest = file_hash(pdf_bytes)

        cached = self._cache.load(digest, self.ENGINE_NAME, self._dpi)
        if cached is not None:
            logger.info("命中 OCR 缓存", file=pdf_path.name)
            return cached

        engine = self._get_engine()
        try:
            with pymupdf.open(pdf_path) as document:
                page_lines = tuple(
                    self._recognize_page(engine, page, page_no=index + 1)
                    for index, page in enumerate(document)
                )
        except Exception as error:  # OCR 引擎异常类型不稳定，统一包装
            raise ParsingError(
                f"RapidOCR 解析失败：{pdf_path.name}（{error}）"
            ) from error

        # OCR 没有版式信息，标题只能靠编号规则识别，字号参数保持 None。
        builder = MarkdownBuilder(body_font_size=None)
        for lines in page_lines:
            builder.start_page()
            for line in lines:
                builder.add_line(line)
        markdown, page_offsets = builder.build()

        pages = tuple(
            ParsedPage(
                page_no=index + 1,
                text="\n".join(line.text for line in lines),
            )
            for index, lines in enumerate(page_lines)
        )
        char_count = sum(len(page.text.strip()) for page in pages)
        empty_pages = sum(1 for page in pages if not page.text.strip())
        if char_count == 0:
            status = ParseStatus.FAILED
        elif empty_pages:
            status = ParseStatus.PARTIAL
        else:
            status = ParseStatus.SUCCESS

        document = ParsedDocument(
            file_name=pdf_path.name,
            file_hash=digest,
            pages=pages,
            markdown=markdown,
            page_offsets=page_offsets,
            parse_method=self.method,
            parse_status=status,
            char_count=char_count,
        )
        # 只在识别出内容时缓存：全空的 OCR 结果多为引擎异常或参数错误，
        # 缓存下来会让「修好参数后重跑」仍然拿到空结果。
        if char_count > 0:
            self._cache.save(document, self.ENGINE_NAME, self._dpi)
        return document

    def _recognize_page(
        self,
        engine: object,
        page: pymupdf.Page,
        *,
        page_no: int,
    ) -> tuple[LayoutLine, ...]:
        """识别单页文字。

        Args:
            engine: RapidOCR 实例。
            page: PyMuPDF 页面。
            page_no: 页码，仅用于日志。

        Returns:
            按阅读顺序排列的行。
        """
        pixmap = page.get_pixmap(dpi=self._dpi, colorspace=pymupdf.csRGB)
        image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.width, pixmap.n
        )
        if pixmap.n == 4:
            # RapidOCR 只接受三通道图像；alpha 通道对文字识别没有贡献。
            image = image[:, :, :3]

        result, _elapse = engine(image)
        if not result:
            logger.warning("OCR 未识别到文字", page=page_no)
            return ()

        entries: list[_OcrEntry] = []
        for box, text, score in result:
            if float(score) < self._min_confidence:
                continue
            cleaned = str(text).strip()
            if not cleaned:
                continue
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            entries.append(
                _OcrEntry(
                    text=cleaned,
                    center_y=(min(ys) + max(ys)) / 2,
                    left_x=min(xs),
                )
            )

        return tuple(LayoutLine(text=text) for text in self._merge_rows(entries))

    @staticmethod
    def _merge_rows(entries: list[_OcrEntry]) -> list[str]:
        """按 y 坐标把文本框聚成行，行内按 x 排序。

        Args:
            entries: 本页全部文本框。

        Returns:
            每行的拼接文本。
        """
        if not entries:
            return []
        ordered = sorted(entries, key=lambda entry: (entry.center_y, entry.left_x))
        rows: list[list[_OcrEntry]] = []
        current: list[_OcrEntry] = []
        baseline = ordered[0].center_y
        for entry in ordered:
            if current and abs(entry.center_y - baseline) > _ROW_TOLERANCE_PX:
                rows.append(current)
                current = []
                baseline = entry.center_y
            current.append(entry)
        if current:
            rows.append(current)

        merged: list[str] = []
        for row in rows:
            row.sort(key=lambda entry: entry.left_x)
            merged.append(" ".join(entry.text for entry in row))
        return merged
