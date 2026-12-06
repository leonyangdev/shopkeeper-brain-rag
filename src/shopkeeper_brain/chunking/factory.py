"""切分层工厂。

职责：按配置产出切片器实例。

在分层中的位置：能力层 chunking 的装配点。具体策略通过注册表解析，
本模块不再硬编码任何策略名 —— 新增策略时这里无需修改。

设计要点：
- **工厂只做「查表 + 调用」**：策略的构造参数差异由各策略自己的 builder
  负责。若把参数映射写在工厂里，每加一种策略都要改工厂，可插拔就落空了。
- **报错信息由注册表统一给出**：未注册的策略会列出全部可选值，
  避免用户看到「不支持 recursive」却不知道有哪些值。
"""

from shopkeeper_brain.chunking.base import BaseChunker
from shopkeeper_brain.chunking.registry import get_chunker_builder
from shopkeeper_brain.config.settings import Settings


def build_chunker(settings: Settings) -> BaseChunker:
    """装配切片器。

    Args:
        settings: 全局配置。`chunk_strategy` 决定使用哪种策略实现。

    Returns:
        切片器实例。

    Raises:
        ConfigError: 配置的策略未注册。
    """
    return get_chunker_builder(settings.chunk_strategy)(settings)
