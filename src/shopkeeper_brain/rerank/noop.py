"""空精排实现（Null Object 模式）。

职责：原样透传候选列表，只做截断，不做任何重新打分。

在分层中的位置：能力层 rerank 的降级实现。

设计要点：
- **为什么需要它**：`enable_rerank=False` 时，编排层需要一条「不改变行为」
  的路径。用空对象替代 if 判断，可以让调用方始终以同一种方式使用精排器，
  也让单测能覆盖「关闭精排」的完整链路。
- **为什么只截断不重排**：关闭精排的语义就是「保持融合顺序」。如果这里
  再做任何排序，A/B 对照就无法归因到精排本身。
"""

from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.rerank.base import BaseReranker


class NoopReranker(BaseReranker):
    """透传精排器。"""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """原样返回前 `top_k` 条。

        Args:
            query: 查询文本。空实现不使用，但保留参数以符合契约。
            chunks: 候选切片。
            top_k: 返回数量上限。小于等于 0 时返回空列表。

        Returns:
            截断后的原列表。
        """
        if top_k <= 0:
            return []
        return chunks[:top_k]
