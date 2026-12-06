"""图片描述器工厂。

职责：按配置决定是否启用视觉模型，并产出唯一实例。

在分层中的位置：能力层 image_processing 的装配点。编排层只拿
`BaseImageDescriber | None`，不关心具体模型。

设计要点：
- **关闭时返回 None 而不是空对象**：调用方据此完全跳过图片增强，
  Markdown 保留 MinerU 原始图片引用，行为与 v2.1 一致。若返回空对象，
  仍会走上传流程，只是描述为空，容易产生「配置关了却还在写 MinIO」的误解。
- **模型实例必须复用**：加载 8GB 权重很贵，`lru_cache` 保证一个进程内
  只加载一次；索引 45 份文档不会反复加载。
"""

from functools import lru_cache

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.image_processing.base import BaseImageDescriber
from shopkeeper_brain.image_processing.qwen_vl_describer import QwenVlDescriber


@lru_cache(maxsize=2)
def _build_describer(
    model: str,
    max_tokens: int,
) -> BaseImageDescriber:
    """按模型名与 token 上限构造描述器。"""
    return QwenVlDescriber(model=model, max_tokens=max_tokens)


def get_image_describer(settings: Settings) -> BaseImageDescriber | None:
    """获取图片描述器。

    Args:
        settings: 全局配置。

    Returns:
        启用时返回 Qwen2.5-VL 描述器；`IMAGE_VISION_ENABLED=false` 时返回 None。
    """
    if not settings.image_vision_enabled:
        return None
    return _build_describer(
        settings.image_vision_model,
        settings.image_vision_max_tokens,
    )


def reset_image_describer_cache() -> None:
    """清除描述器缓存。仅供测试使用。"""
    _build_describer.cache_clear()
