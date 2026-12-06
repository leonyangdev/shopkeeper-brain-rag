"""切片策略注册表。

职责：维护「策略名 → 构造函数」映射，让工厂按配置产出切片器。

在分层中的位置：能力层 chunking 的装配基础设施，被 `factory.py` 与
`builtin.py` 使用。

设计要点：
- **为什么用注册表而不是 if/elif**：新增一种切片策略时，`factory.py` 与
  流水线都不需要改，只要写一个实现类并完成注册即可。这是 v2.1 可插拔
  要求的落点 —— 策略的「名字」是配置契约，装配代码只认注册表。
- **为什么注册发生在模块导入时**：注册动作放在 `builtin.py`，由
  `chunking/__init__.py` 导入触发。这样任何 `from shopkeeper_brain.chunking...`
  的调用方拿到工厂函数时，内置策略一定已经注册完成，不需要显式初始化。
- **重复注册直接抛错**：策略名与配置项 `CHUNK_STRATEGY` 一一对应。静默
  覆盖会让「配的是 A、跑的却是 B」，这类问题在检索指标上只表现为
  「效果莫名其妙变差」，排查成本极高。
"""

from collections.abc import Callable

from shopkeeper_brain.chunking.base import BaseChunker
from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.exceptions import ConfigError

# 构造函数签名：接收完整配置，返回可直接使用的切片器。
# 用构造函数而不是类本身，是因为不同策略的参数完全不同（递归切分要
# chunk_size，未来的语义切分可能要模型名），工厂无法统一映射。
ChunkerBuilder = Callable[[Settings], BaseChunker]

_BUILDERS: dict[str, ChunkerBuilder] = {}


def register_chunker(name: str) -> Callable[[ChunkerBuilder], ChunkerBuilder]:
    """把构造函数注册为一种切片策略。

    用法：

    ```python
    @register_chunker("semantic")
    def _build_semantic_chunker(settings: Settings) -> BaseChunker:
        return SemanticChunker(model=settings.embedding_model)
    ```

    Args:
        name: 策略名，必须与 `CHUNK_STRATEGY` 的取值一致。

    Returns:
        装饰器。

    Raises:
        ConfigError: 同名策略已注册。重复注册说明两个实现抢同一个配置值，
            继续执行无法确定该用哪一个。
    """

    def decorator(builder: ChunkerBuilder) -> ChunkerBuilder:
        if name in _BUILDERS:
            raise ConfigError(f"切片策略 `{name}` 重复注册")
        _BUILDERS[name] = builder
        return builder

    return decorator


def available_chunk_strategies() -> tuple[str, ...]:
    """返回全部已注册策略名（按字典序，保证报错信息稳定）。"""
    return tuple(sorted(_BUILDERS))


def get_chunker_builder(name: str) -> ChunkerBuilder:
    """按策略名取构造函数。

    Args:
        name: 配置中的策略名。

    Returns:
        构造函数。

    Raises:
        ConfigError: 策略未注册。错误消息里列出全部可选值，避免用户去翻代码。
    """
    builder = _BUILDERS.get(name)
    if builder is None:
        raise ConfigError(
            f"CHUNK_STRATEGY={name} 未注册，可选：{list(available_chunk_strategies())}"
        )
    return builder
