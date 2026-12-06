"""内置切片策略注册。

职责：把项目内置的切片策略登记到注册表，是「策略清单」的唯一维护点。

在分层中的位置：能力层 chunking 的注册模块，由 `chunking/__init__.py`
导入以触发注册。

设计要点：
- **新增策略只改这里**：实现类放在独立模块，然后在 `builtin.py` 增加一个
  builder 并标注 `@register_chunker("名字")`。`factory.py`、索引流水线、
  评测脚本都不需要改，满足 v2.1 的「仅需新增实现 + 完成注册」要求。
- **默认策略保持原构造参数**：`recursive` 仍读取 `CHUNK_SIZE` /
  `CHUNK_OVERLAP`，默认值与 v2.0 完全一致，保证原有行为不变。
- **新策略参数独立**：`best_practice` 使用 `BEST_PRACTICE_*` 配置，避免
  切换策略时被迫改动默认策略的调参值，也避免两套规则共用一个上限。
"""

from shopkeeper_brain.chunking.best_practice import BestPracticeChunker
from shopkeeper_brain.chunking.recursive import RecursiveChunker
from shopkeeper_brain.chunking.registry import register_chunker
from shopkeeper_brain.config.settings import Settings


@register_chunker("recursive")
def _build_recursive_chunker(settings: Settings) -> RecursiveChunker:
    """默认策略：标题感知的递归字符切分。

    参数沿用 v2.0 的 `CHUNK_SIZE` / `CHUNK_OVERLAP`，行为与升级前一致。
    """
    return RecursiveChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


@register_chunker("best_practice")
def _build_best_practice_chunker(settings: Settings) -> BestPracticeChunker:
    """v2.1 新增策略：标题切分 + 超长递归切分 + 短块双向合并。

    参数独立配置。默认值（300 / 30 / 80）来自参考脚本的实验结论。
    """
    return BestPracticeChunker(
        chunk_size=settings.best_practice_chunk_size,
        chunk_overlap=settings.best_practice_chunk_overlap,
        min_chunk_size=settings.best_practice_min_chunk_size,
    )
