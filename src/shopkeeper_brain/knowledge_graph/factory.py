"""知识图谱能力层工厂。

职责：按配置产出实体抽取器实现。

在分层中的位置：能力层 knowledge_graph 的装配点。

设计要点：
- 抽取器的启用条件与图存储保持一致（都看 `neo4j_enabled`）：
  只启用一个会得到「抽了但存不进去」或「能存但没东西可存」的半残状态。
- 阶段 5 在这里加一个分支即可，索引流水线零修改。
"""

from functools import lru_cache

from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.exceptions import ConfigError
from shopkeeper_brain.knowledge_graph.base import BaseEntityExtractor
from shopkeeper_brain.knowledge_graph.null_extractor import NullEntityExtractor


@lru_cache(maxsize=4)
def _build_entity_extractor(neo4j_enabled: bool) -> BaseEntityExtractor:
    """按配置构造抽取器。

    Args:
        neo4j_enabled: 是否启用知识图谱。

    Returns:
        抽取器实现。

    Raises:
        ConfigError: 启用了图谱但抽取器实现尚未接入。
    """
    if not neo4j_enabled:
        return NullEntityExtractor()

    # TODO(阶段 5): 返回 LLMEntityExtractor(llm_client=..., schema=...)。
    #   与图存储工厂同理：显式报错优于静默降级，避免图谱「看似启用实则无效」。
    raise ConfigError(
        "NEO4J_ENABLED=true 但实体抽取器尚未接入（阶段 5 提供）。请先设为 false。"
    )


def get_entity_extractor(settings: Settings | None = None) -> BaseEntityExtractor:
    """获取实体抽取器。

    Args:
        settings: 配置。省略时使用全局单例。

    Returns:
        阶段 1~4 恒为 `NullEntityExtractor`。
    """
    resolved = settings or get_settings()
    return _build_entity_extractor(resolved.neo4j_enabled)


def reset_entity_extractor_cache() -> None:
    """清除抽取器缓存。仅供测试使用。"""
    _build_entity_extractor.cache_clear()
