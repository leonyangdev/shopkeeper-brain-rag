"""实体关系抽取的空对象实现。

职责：作为阶段 1~4 的默认抽取器，使索引流水线无需任何条件判断即可运行。

在分层中的位置：能力层 knowledge_graph 的具体实现。

设计要点：
- 返回**等长的空结果列表**而不是空列表：调用方按索引一一对应地回写
  `entity_ids`，若长度不一致会导致切片与结果错位。这个约束在空实现里
  就确立，真实实现也必须遵守。

阶段 5 启用方式：`NEO4J_ENABLED=true` 后工厂改为返回 `LLMEntityExtractor`。
"""

from shopkeeper_brain.core.chunk import Chunk
from shopkeeper_brain.core.graph import ExtractionResult
from shopkeeper_brain.knowledge_graph.base import BaseEntityExtractor


class NullEntityExtractor(BaseEntityExtractor):
    """不做任何抽取的实体抽取器。

    阶段 1~4 的默认实现。索引时 `entity_ids` 会被写成空元组，
    与 Milvus schema 中预留的 `entity_ids` 字段兼容。
    """

    def extract(self, chunk: Chunk) -> ExtractionResult:
        """返回空抽取结果。"""
        return ExtractionResult()

    def extract_batch(self, chunks: list[Chunk]) -> list[ExtractionResult]:
        """返回与输入等长的空结果列表。

        长度必须一致，详见模块 docstring 的说明。
        """
        return [ExtractionResult() for _ in chunks]
