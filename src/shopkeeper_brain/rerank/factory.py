"""精排工厂。

职责：按配置产出精排实现，并保证进程内只加载一次模型。

在分层中的位置：能力层 rerank 的装配点。编排层只依赖 `BaseReranker`。

设计要点：
- 缓存实例，理由与嵌入器相同：精排模型约 2GB，索引/评测/API 多个入口
  反复新建会反复加载直到 OOM。
- 缓存键取模型相关配置值而不是 `Settings` 对象，保证可哈希且语义明确。
"""

from functools import lru_cache
from pathlib import Path

from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.rerank.base import BaseReranker
from shopkeeper_brain.rerank.bge_reranker import BgeReranker


@lru_cache(maxsize=2)
def _build_reranker(
    model_id: str,
    hf_home: str,
    device: str,
    batch_size: int,
) -> BaseReranker:
    """构造精排器。"""
    return BgeReranker(
        model_id=model_id,
        hf_home=Path(hf_home),
        device=device,
        batch_size=batch_size,
    )


def get_reranker(settings: Settings | None = None) -> BaseReranker:
    """获取进程级精排器。

    Args:
        settings: 配置。省略时使用全局单例。

    Returns:
        精排器实例。
    """
    resolved = settings or get_settings()
    return _build_reranker(
        resolved.reranker_model,
        str(resolved.hf_home),
        resolved.rerank_device,
        resolved.embedding_batch_size * 4,
    )


def reset_reranker_cache() -> None:
    """清除精排器缓存。仅供测试使用。"""
    _build_reranker.cache_clear()
