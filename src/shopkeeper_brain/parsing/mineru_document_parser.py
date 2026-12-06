"""MinerU 文档解析策略。

职责：把 MinerU 从「扫描件专用 OCR 引擎」提升为可选的整篇 PDF 解析器：
      所有 PDF 都交给 MinerU 的版面模型处理，产出与原有解析路径结构一致的
      `ParsedDocument`（逐页文本 + Markdown + 页偏移）。

在分层中的位置：能力层 parsing 的策略实现，实现 `BaseDocumentParser` 契约。
流水线通过工厂拿到本类后，只调用 `inspect` 与 `parse`，不感知 MinerU。

设计要点：
- **为什么单独做一个策略类而不是在 `AutoDocumentParser` 里加分支**：
  解析策略与切片策略一样应该是可插拔的。`AutoDocumentParser` 的职责是
  「按文字层路由」；「全量走 MinerU」是另一条策略，混进路由类会让
  `if strategy == "mineru"` 散落在路由逻辑里，未来加第三种解析器又要改。
- **为什么仍复用 `MineruParser`**：CLI 调用、输出解析、页码恢复、缓存
  这些细节已经封装在 `MineruParser` 里。本类只负责「让所有文件都走它」
  与「写人工可读 Markdown」两件事，避免复制一份子进程代码。
- **解析缓存直接复用**：`MineruParser` 自己按文件哈希缓存结构化产物，
  所以重建索引时不会重复跑 MinerU。`write_markdown` 是给人看与出题用的
  旁路产物，与 `AutoDocumentParser` 的行为保持一致。
- **默认不启用**：`PARSER_STRATEGY=auto` 时工厂不会构造本类，v2.0 的
  解析行为完全不变。MinerU 未安装时工厂会直接报配置错误，而不是静默
  回退到 PyMuPDF —— 用户明确选择了 MinerU，静默换引擎会让表格还原能力
  的评估结果失真。
"""

from pathlib import Path

from shopkeeper_brain.core.document import ParsedDocument
from shopkeeper_brain.parsing.base import (
    BaseDocumentParser,
    BaseParser,
    TextLayerReport,
)
from shopkeeper_brain.parsing.parsed_cache import ParsedCache
from shopkeeper_brain.parsing.text_layer_detector import TextLayerDetector
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class MineruDocumentParser(BaseDocumentParser):
    """全量使用 MinerU 解析 PDF 的策略。"""

    def __init__(
        self,
        detector: TextLayerDetector,
        parser: BaseParser,
        cache: ParsedCache,
    ) -> None:
        """初始化。

        Args:
            detector: 文字层探测器。流水线需要逐页原始文本计算文档 ID，
                即使实际解析走 MinerU，也必须先探测。
            parser: MinerU 解析器（`BaseParser` 实现）。用抽象类型而不是
                具体类，单测可以注入假解析器，不必真的安装 MinerU。
            cache: 解析缓存，用于写人工可读 Markdown。
        """
        self._detector = detector
        self._parser = parser
        self._cache = cache

    def inspect(self, pdf_path: Path) -> TextLayerReport:
        """探测文字层，供流水线计算内容哈希与文档 ID。"""
        return self._detector.inspect(pdf_path)

    def parse(
        self,
        pdf_path: Path,
        *,
        report: TextLayerReport | None = None,
    ) -> ParsedDocument:
        """用 MinerU 解析一份 PDF。

        Args:
            pdf_path: PDF 路径。
            report: 已探测结果。MinerU 不需要它，保留参数是为了满足
                `BaseDocumentParser` 契约并与其他策略保持一致。

        Returns:
            解析产物。

        Raises:
            ParsingError: MinerU 未安装、执行失败或超时。
        """
        document = self._parser.parse(pdf_path)
        self._cache.write_markdown(document)
        logger.info(
            "MinerU 解析完成",
            file=pdf_path.name,
            pages=document.page_count,
            chars=document.char_count,
            status=str(document.parse_status),
            has_text_layer=report.has_text_layer if report else None,
        )
        return document
