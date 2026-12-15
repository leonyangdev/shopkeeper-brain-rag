"""召回抽象契约。

职责：定义「给定问题，返回候选切片」的统一接口。

在分层中的位置：能力层 retrieval 的抽象部分。编排层与评测脚本只依赖本文件，
不直接 import 具体召回实现。

设计要点：
- **为什么每路召回要自带 `source`**：融合阶段需要知道每条结果来自哪一路，
  才能按路应用不同权重、在评测里拆解「稠密贡献了多少、稀疏贡献了多少」。
  若由调用方记住「这是第几个参数返回的」，一旦并行执行顺序变化就会错配。
- **为什么 `retrieve` 返回 `RetrievedChunk` 而不是 `Chunk`**：检索结果需要
  携带分数与来源，这两项是召回的产物，不属于切片本身。复用领域模型可以
  让融合、精排、生成、引用四条下游链路共享同一份数据结构。
- **为什么抽象层不出现 `settings.enable_xxx`**：开关由编排层读取后决定
  注册哪些实现。能力层只被选择，不被判断，才能独立测试与复用。
"""

from abc import ABC, abstractmethod
from typing import Protocol

from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.product_scope import ProductScope
from shopkeeper_brain.core.retrieval import RetrievedChunk


class BaseEntityLinker(Protocol):
    """图路只需要将问题转换成起点，不应依赖实体抽取或具体链接算法。"""

    def link(self, query: str) -> list[str]:
        """从查询中识别图实体，保留链接器给出的优先顺序。

        Args:
            query: 本轮检索式，可能包含补查时的桥接实体。

        Returns:
            起点 ID，无匹配时返回空列表。

        Raises:
            StorageError: 无法读取图谱实体目录。
        """
        ...


class BaseRetriever(ABC):
    """单路召回契约。"""

    @property
    @abstractmethod
    def source(self) -> RecallSource:
        """该路的来源标记。

        同一实例的返回值必须稳定：注册表用它作为字典键，
        并行执行时再用它把结果写回正确的路。
        """

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        scope: ProductScope | None = None,
    ) -> list[RetrievedChunk]:
        """召回与查询最相关的切片。

        Args:
            query: 用户问题。允许为空字符串，由实现决定是返回空列表还是报错。
            top_k: 返回数量上限。
            tenant_id: 租户过滤。省略时由存储层决定是否过滤。
            scope: 用户明确指定的型号范围。缺省时沿用全库检索。
            expr: 额外的标量过滤表达式，如按型号过滤。

        Returns:
            按相关性降序的候选切片，`source` 必须等于 `self.source`。

        Raises:
            RetrievalError: 向量化或存储检索失败。
        """

    def complete_evidence(
        self,
        candidates: list[RetrievedChunk],
        *,
        limit: int,
        tenant_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """补齐候选的原文依赖。默认无可追溯关系，返回空补充。"""
        return []
