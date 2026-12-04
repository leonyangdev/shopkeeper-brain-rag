"""向量化工厂。

职责：按配置产出向量化器，并保证进程内只加载一次模型。

在分层中的位置：能力层 embedding 的装配点。

设计要点：
- **为什么缓存实例**：BGE-M3 加载需要数秒并占用数百 MB 内存。索引脚本、
  API 服务（阶段 4）都会多次获取嵌入器，每次新建会反复加载模型直到 OOM。
  缓存键取模型相关的全部配置，配置变化时自然得到新实例。
"""

from functools import lru_cache
from pathlib import Path

from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.embedding.base import BaseEmbedder
from shopkeeper_brain.embedding.bge_m3_embedder import BgeM3Embedder


@lru_cache(maxsize=2)
def _build_embedder(
    model_id: str,
    hf_home: str,
    device: str,
    batch_size: int,
    max_length: int,
) -> BaseEmbedder:
    """构造嵌入器。参数取原始配置值，保证缓存键可哈希且语义明确。"""
    return BgeM3Embedder(
        model_id=model_id,
        hf_home=Path(hf_home),
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )


def get_embedder(settings: Settings | None = None) -> BaseEmbedder:
    """获取进程级向量化器。

    Args:
        settings: 配置。省略时使用全局单例。

    Returns:
        向量化器实例。
    """
    resolved = settings or get_settings()
    return _build_embedder(
        resolved.embedding_model,
        str(resolved.hf_home),
        resolved.embedding_device,
        resolved.embedding_batch_size,
        resolved.embedding_max_length,
    )


def reset_embedder_cache() -> None:
    """清除嵌入器缓存。仅供测试使用。"""
    _build_embedder.cache_clear()
