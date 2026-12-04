"""切片器抽象契约。

职责：定义「解析产物 + 文档元数据 → 切片列表」的接口。

在分层中的位置：能力层 chunking 的抽象部分。

设计要点：
- **为什么传入完整的 `DocumentMetadata` 而不是只传 doc_id**：切片元数据需要
  继承租户、文件名等文档级字段。如果只传 doc_id，切片器就得回查文档，
  在流水线里制造一次不必要的依赖；而文档元数据在切片时本来就已构造好。
- **为什么切片器不负责向量化**：切片是纯文本操作，向量化是模型操作。
  分开后单测可以在不加载模型的前提下覆盖所有切分边界。
"""

from abc import ABC, abstractmethod

from shopkeeper_brain.core.chunk import Chunk
from shopkeeper_brain.core.document import DocumentMetadata, ParsedDocument


class BaseChunker(ABC):
    """切片器契约。"""

    @abstractmethod
    def chunk(
        self,
        document: ParsedDocument,
        metadata: DocumentMetadata,
    ) -> list[Chunk]:
        """把解析产物切成有序切片。

        Args:
            document: 解析产物，提供 Markdown 与页偏移。
            metadata: 文档元数据，切片从中继承 doc_id、文件名、租户等字段。

        Returns:
            按文档内顺序排列的切片。空文档返回空列表，不抛异常 ——
            「解析出来没有文字」是可预期的语料问题，应由上层记录并跳过。
        """
