"""知识图谱能力层工厂。

职责：按配置构造索引时的实体抽取器、提问时的实体链接器和上下文增强器。

在分层中的位置：能力层 knowledge_graph 的装配点。它是「抽取器 + 图存储」
的唯一组合处，业务代码只拿到 `BaseEntityExtractor` 接口。

设计要点：
- 抽取器的启用条件与图存储保持一致（都看 `neo4j_enabled`）：
  只启用一个会得到「抽了但存不进去」或「能存但没东西可存」的半残状态。
- 启用时返回 `PersistingEntityExtractor` 包装器，把写图副作用收敛在
  能力层，索引流水线因此不需要任何图谱分支。
- 缓存 key 用不可变的 `_ExtractorSignature` 而不是 `Settings`：
  `Settings` 是可变模型且不可哈希，直接缓存会失效或命中错误实例。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.exceptions import ConfigError
from shopkeeper_brain.generation.litellm_client import LiteLLMClient
from shopkeeper_brain.knowledge_graph.augmenter import (
    GraphAugmenter,
    Neo4jGraphAugmenter,
    NoopGraphAugmenter,
)
from shopkeeper_brain.knowledge_graph.base import BaseEntityExtractor
from shopkeeper_brain.knowledge_graph.entity_linker import EntityLinker
from shopkeeper_brain.knowledge_graph.llm_extractor import LLMEntityExtractor
from shopkeeper_brain.knowledge_graph.null_extractor import NullEntityExtractor
from shopkeeper_brain.knowledge_graph.persisting_extractor import (
    PersistingEntityExtractor,
)
from shopkeeper_brain.knowledge_graph.rule_extractor import RuleEntityExtractor
from shopkeeper_brain.storage.factory import get_graph_store

if TYPE_CHECKING:
    from shopkeeper_brain.storage.graph_base import BaseGraphStore


def build_entity_linker(
    graph_store: BaseGraphStore, *, expand_families: bool
) -> EntityLinker:
    """创建问题到图实体的链接器，复用召回时的同一个图存储。

    Args:
        graph_store: 当前请求使用的图存储，允许为空对象。
        expand_families: 是否把系列名展开为图中的成员。旧置信度策略保持原行为。

    Returns:
        尚未读取实体目录的链接器，关闭图路不产生数据库访问。

    Raises:
        无。存储错误仅会在实际链接时发生。
    """
    return EntityLinker(graph_store, expand_families=expand_families)


def build_graph_augmenter(
    graph_store: BaseGraphStore | None, *, max_hops: int, max_paths: int
) -> GraphAugmenter:
    """为需要后置扩图的链路装配增强器，避免 API 直接依赖 Neo4j 实现。

    Args:
        graph_store: 编排层仅在需要追加关系链时传入。已绑定原文的路径无需再查。
        max_hops: 与图谱召回一致的路径跳数上限。
        max_paths: 后置查询的候选路径上限。

    Returns:
        有存储时使用实体链接和路径查询，否则使用原样保留切片的空对象。

    Raises:
        无。工厂只注入依赖，实际查询发生在增强阶段。
    """
    if graph_store is None:
        return NoopGraphAugmenter()
    return Neo4jGraphAugmenter(
        graph_store,
        build_entity_linker(graph_store, expand_families=False),
        max_hops=max_hops,
        max_paths=max_paths,
    )


@dataclass(frozen=True)
class _ExtractorSignature:
    """构造抽取器所需的全部配置值。

    单独定义而不是直接缓存 `Settings`：这个对象不可变、可哈希，
    并且字段变化会自然产生新的缓存条目。
    """

    provider: str
    model: str
    api_key: str
    base_url: str
    timeout_seconds: float
    window_chars: int
    max_tokens: int
    concurrency: int
    cache_dir: Path
    enable_thinking: bool


@lru_cache(maxsize=4)
def _build_llm_extractor(signature: _ExtractorSignature) -> LLMEntityExtractor:
    """构造底层 LLM 抽取器。"""
    llm = LiteLLMClient(
        provider=signature.provider,
        model=signature.model,
        api_key=signature.api_key,
        base_url=signature.base_url,
        # 抽取要的是稳定复现，不是创造性。温度固定 0，
        # 避免同一份文档两次索引得到不同的图谱。
        temperature=0.0,
        max_tokens=signature.max_tokens,
        timeout_seconds=signature.timeout_seconds,
        enable_thinking=signature.enable_thinking,
    )
    return LLMEntityExtractor(
        llm,
        window_chars=signature.window_chars,
        max_tokens=signature.max_tokens,
        concurrency=signature.concurrency,
        cache_dir=signature.cache_dir,
    )


def get_entity_extractor(settings: Settings | None = None) -> BaseEntityExtractor:
    """获取实体抽取器。

    Args:
        settings: 配置。省略时使用全局单例。

    Returns:
        未启用图谱时返回 `NullEntityExtractor`；启用后返回带写图副作用的
        `PersistingEntityExtractor`。

    Raises:
        ConfigError: 显式选择 LLM 抽取但没有可用的模型配置，或图存储配置无效。
    """
    resolved = settings or get_settings()
    if not resolved.neo4j_enabled:
        return NullEntityExtractor()
    if resolved.graph_extract_strategy == "rules":
        return PersistingEntityExtractor(
            RuleEntityExtractor(), get_graph_store(resolved)
        )

    model = resolved.graph_extract_model or resolved.llm_model
    if not model:
        raise ConfigError(
            "NEO4J_ENABLED=true 但 GRAPH_EXTRACT_MODEL 与 LLM_MODEL 均为空。"
            "抽取需要模型，请至少配置一个。"
        )

    signature = _ExtractorSignature(
        provider=resolved.llm_provider,
        model=model,
        api_key=resolved.llm_api_key,
        base_url=resolved.llm_base_url,
        timeout_seconds=resolved.llm_timeout_seconds,
        window_chars=resolved.graph_extract_window_chars,
        max_tokens=resolved.graph_extract_max_tokens,
        concurrency=resolved.graph_extract_concurrency,
        cache_dir=resolved.graph_extract_cache_dir,
        enable_thinking=resolved.llm_enable_thinking,
    )
    return PersistingEntityExtractor(
        _build_llm_extractor(signature),
        get_graph_store(resolved),
    )


def reset_entity_extractor_cache() -> None:
    """清除抽取器缓存。仅供测试使用。"""
    _build_llm_extractor.cache_clear()
