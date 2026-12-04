"""实体关系抽取抽象接口。

职责：定义「从切片中抽取实体与关系」的契约。

在分层中的位置：能力层 knowledge_graph 的抽象部分。

设计要点：
- **为什么要抽象而不是直接写 LLM 抽取**：抽取是昂贵操作（每块调一次 LLM）。
  阶段 1~4 不需要图谱，用空对象跳过即可；阶段 5 再换成真实实现，
  索引流水线的代码完全不用改。
- `extract` 是同步签名：抽取本身是 CPU/IO 密集，但调用方在索引流水线里
  逐块处理，并发由流水线层用线程池控制。把并发细节放进实现里会导致
  空实现也需要考虑线程安全，得不偿失。
"""

from abc import ABC, abstractmethod

from shopkeeper_brain.core.chunk import Chunk
from shopkeeper_brain.core.graph import ExtractionResult


class BaseEntityExtractor(ABC):
    """实体关系抽取契约。"""

    @abstractmethod
    def extract(self, chunk: Chunk) -> ExtractionResult:
        """从切片中抽取实体与关系。

        Args:
            chunk: 待抽取的切片。

        Returns:
            抽取结果。未抽到任何内容时应返回空结果而非 None，
            让调用方无需做 None 判断。
        """

    @abstractmethod
    def extract_batch(self, chunks: list[Chunk]) -> list[ExtractionResult]:
        """批量抽取。

        提供批量接口而不是让调用方循环调用 `extract`：真实实现可以借此
        合并请求、摊薄 LLM 调用开销，而空实现只需返回等长空列表。

        Args:
            chunks: 待抽取的切片列表。

        Returns:
            与输入等长、顺序一致的结果列表。
        """
