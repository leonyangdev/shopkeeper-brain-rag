"""解析层工厂。

职责：按配置装配「文字层 + OCR」的解析策略，是解析层唯一的装配点。

在分层中的位置：能力层 parsing 的装配点。流水线通过本函数拿到
`BaseDocumentParser`，不直接依赖任何具体解析器。

设计要点：
- **OCR 引擎回退是显式的**：配置了 MinerU 但机器上没装，直接报错会让
  「换台机器就跑不起来」；静默回退又可能让人误以为在用 MinerU 的表格能力。
  因此回退时打 warning，并在解析产物元数据里如实记录实际引擎（rapidocr）。
- **配置错误尽早抛**：未知的 `PARSER_STRATEGY` 或 `OCR_ENGINE` 在装配阶段
  就抛 `ConfigError`，而不是等到解析第一份 PDF 时才失败。
"""

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.exceptions import ConfigError
from shopkeeper_brain.parsing.auto_parser import AutoDocumentParser
from shopkeeper_brain.parsing.base import BaseDocumentParser
from shopkeeper_brain.parsing.mineru_parser import MineruParser
from shopkeeper_brain.parsing.parsed_cache import ParsedCache
from shopkeeper_brain.parsing.pymupdf_parser import PymupdfParser
from shopkeeper_brain.parsing.rapidocr_parser import RapidOcrParser
from shopkeeper_brain.parsing.text_layer_detector import TextLayerDetector
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

_VALID_STRATEGIES = {"auto", "text_layer", "ocr"}
_VALID_OCR_ENGINES = {"mineru", "rapidocr"}


def build_document_parser(settings: Settings) -> BaseDocumentParser:
    """装配文档解析策略。

    Args:
        settings: 全局配置。

    Returns:
        可直接使用的文档解析器。

    Raises:
        ConfigError: 策略或引擎配置非法，或所选引擎不可用且无法回退。
    """
    if settings.parser_strategy not in _VALID_STRATEGIES:
        raise ConfigError(
            f"PARSER_STRATEGY={settings.parser_strategy} 非法，"
            f"可选：{sorted(_VALID_STRATEGIES)}"
        )
    if settings.ocr_engine not in _VALID_OCR_ENGINES:
        raise ConfigError(
            f"OCR_ENGINE={settings.ocr_engine} 非法，可选：{sorted(_VALID_OCR_ENGINES)}"
        )

    cache = ParsedCache(settings.parsed_dir)
    ocr_parser = _build_ocr_parser(settings, cache)

    return AutoDocumentParser(
        detector=TextLayerDetector(),
        text_parser=PymupdfParser(),
        ocr_parser=ocr_parser,
        cache=cache,
        strategy=settings.parser_strategy,
        allow_ocr=settings.ocr_enabled,
    )


def _build_ocr_parser(
    settings: Settings,
    cache: ParsedCache,
) -> RapidOcrParser | MineruParser:
    """按配置构造 OCR 解析器。

    Args:
        settings: 全局配置。
        cache: 解析缓存。

    Returns:
        OCR 解析器。MinerU 不可用时回退 RapidOCR。

    Raises:
        ConfigError: 选择的引擎不可用且没有可用回退。
    """
    if settings.ocr_engine == "mineru":
        if MineruParser.is_available():
            return MineruParser(cache)
        logger.warning(
            "未找到 MinerU，回退到 RapidOCR。"
            "若需要表格结构识别，请安装 MinerU 后重启。",
            configured_engine=settings.ocr_engine,
        )

    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError as error:
        raise ConfigError(
            "未安装 RapidOCR，无法处理扫描件。请执行 `uv sync` 安装依赖。"
        ) from error

    return RapidOcrParser(
        cache=cache,
        dpi=settings.ocr_dpi,
        min_confidence=settings.ocr_min_confidence,
    )
