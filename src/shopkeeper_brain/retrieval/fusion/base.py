"""多路召回融合抽象契约。

职责：定义「把多路召回结果合并成一份排序列表」的接口。

在分层中的位置：能力层 retrieval 的抽象部分。编排层只依赖本文件，
具体融合算法由组合根注入。

设计要点：
- **为什么融合是独立能力而不是召回内部的步骤**：融合算法会被替换
  （RRF、加权分数、学习型融合），而召回实现不应因为融合策略变化而改动。
  拆开后，消融实验可以固定召回、只切换融合，归因才干净。
- **为什么接口输入是 `Mapping[RecallSource, ...]`**：融合必须知道每条
  结果来自哪一路，才能应用每路权重，并在评测里拆解各路的独立贡献。
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping

from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk


class BaseFusion(ABC):
    """多路召回融合契约。"""

    @abstractmethod
    def fuse(
        self,
        results: Mapping[RecallSource, list[RetrievedChunk]],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """融合多路召回结果。

        Args:
            results: 各召回源的结果。允许某一路为空列表或整个 key 缺失，
                对应开关关闭或该路无命中，此时自动跳过而不报错。
            top_k: 返回数量上限。

        Returns:
            融合后的候选列表，按融合分数降序。同一 chunk 来自多路时只保留
            一条，分数为各路融合分数之和。
        """
