"""切分层工厂。

职责：按配置产出切片器实例。

在分层中的位置：能力层 chunking 的装配点。
"""

from shopkeeper_brain.chunking.base import BaseChunker
from shopkeeper_brain.chunking.recursive import RecursiveChunker
from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.exceptions import ConfigError


def build_chunker(settings: Settings) -> BaseChunker:
    """装配切片器。

    Args:
        settings: 全局配置。

    Returns:
        切片器实例。

    Raises:
        ConfigError: 配置了尚未实现的切片策略。
    """
    if settings.chunk_strategy == "recursive":
        return RecursiveChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    raise ConfigError(
        f"CHUNK_STRATEGY={settings.chunk_strategy} 尚未实现，当前仅支持 recursive。"
    )
