"""精排抽象契约。

职责：定义「给定问题与候选切片，重新打分并返回 top_k」的接口。

在分层中的位置：能力层 rerank 的抽象部分。编排层只依赖本文件，
具体模型由组合根注入。

设计要点：
- **为什么精排与召回分开**：召回追求「尽量不漏」，可以用低成本的双塔或
  倒排快速扫过全库；精排追求「排得准」，用 cross-encoder 把问题与每个
  候选拼在一起做交互编码，成本高但只处理几十条候选。两阶段的目标与
  成本结构完全不同，混在一起会限制各自选型。
- **为什么输入是 `RetrievedChunk` 而不是纯文本**：精排要保留来源、元数据
  与图谱关系链，供下游引用展示；只传文本会让精排后的结果丢失可解释性。
"""

from abc import ABC, abstractmethod

from shopkeeper_brain.core.retrieval import RetrievedChunk


class BaseReranker(ABC):
    """精排契约。"""

    @abstractmethod
    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """按问题与切片的相关性重新排序。

        Args:
            query: 用于打分的查询文本。通常是用户原问题；HyDE 场景下
                仍建议用原问题，因为假设文档只用于召回，不适合做相关性判定。
            chunks: 候选切片，通常来自融合后的前 N 条。
            top_k: 返回数量上限。

        Returns:
            按精排分数降序的候选列表。`source` 保留原来源，`score` 替换为
            精排分数，`rank` 更新为精排后的名次。

        Raises:
            RerankError: 模型加载失败或推理异常。
        """
