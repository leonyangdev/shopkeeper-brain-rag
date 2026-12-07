"""查询理解工厂。

职责：按配置产出查询改写器与 HyDE 生成器。

在分层中的位置：能力层 query 的装配点。编排层只依赖 `base.py` 的契约。

设计要点：
- 两个能力共用同一套 LLM 配置，但分别构造。它们可能在不同实验里单独开启，
  共享一个实例会让「只开改写」的实验仍然初始化 HyDE 的依赖。
- LLM 客户端本身很轻（延迟导入 litellm），不需要像本地模型那样做进程级缓存。
"""

from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.generation.litellm_client import LiteLLMClient
from shopkeeper_brain.query.base import (
    BaseHypotheticalDocumentGenerator,
    BaseQueryRewriter,
)
from shopkeeper_brain.query.hypothetical_document import (
    HypotheticalDocumentGenerator,
)
from shopkeeper_brain.query.llm_rewriter import LLMQueryRewriter


def _build_llm(settings: Settings) -> LiteLLMClient:
    """按配置构造 LLM 客户端。"""
    return LiteLLMClient(
        provider=settings.llm_provider,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout_seconds=settings.llm_timeout_seconds,
        enable_thinking=settings.llm_enable_thinking,
    )


def build_query_rewriter(
    settings: Settings | None = None,
) -> BaseQueryRewriter:
    """构造查询改写器。

    Args:
        settings: 配置。省略时使用全局单例。

    Returns:
        LLM 查询改写器。
    """
    resolved = settings or get_settings()
    return LLMQueryRewriter(
        _build_llm(resolved),
        max_tokens=resolved.query_rewrite_max_tokens,
    )


def build_hypothetical_document_generator(
    settings: Settings | None = None,
) -> BaseHypotheticalDocumentGenerator:
    """构造 HyDE 生成器。

    Args:
        settings: 配置。省略时使用全局单例。

    Returns:
        LLM 假设性文档生成器。
    """
    resolved = settings or get_settings()
    return HypotheticalDocumentGenerator(
        _build_llm(resolved),
        max_tokens=resolved.hypothetical_document_max_tokens,
    )
