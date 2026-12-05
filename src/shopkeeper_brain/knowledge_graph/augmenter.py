"""图谱上下文增强。

职责：在生成之前，给已召回的切片补充知识图谱关系链，让答案能解释
「为什么这样推断」，而不只是罗列原文。

在分层中的位置：能力层 knowledge_graph。阶段 2 只接线空实现，
阶段 5 接入 Neo4j 后替换实现，编排层与生成层零修改。

设计要点：
- **为什么空实现要真的被调用，而不是在编排层写 `if graph_enabled`**：
  阶段 5 启用图谱时，若编排层里散落着判断，就要改动流水线本身；
  把差异收敛到空对象，切换实现只改工厂一行。这正是「预留」的验收标准。
- **为什么接口接收整个切片列表而不是单条**：图谱增强通常需要跨切片
  建立实体链接（同一声明里的多个实体合并成一条路径），逐条处理会丢失
  跨切片关系。批量接口为阶段 5 留出优化空间。
- **为什么返回新的列表而不是原地修改**：`RetrievedChunk` 是 frozen 的，
  增强结果通过 `dataclasses.replace` 产生新对象，避免下游拿到被意外
  篡改的中间状态。
"""

from abc import ABC, abstractmethod

from shopkeeper_brain.core.retrieval import RetrievedChunk


class GraphAugmenter(ABC):
    """图谱上下文增强契约。"""

    @abstractmethod
    def augment(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """给召回结果附加图谱关系链。

        Args:
            query: 用户问题，用于实体链接。
            chunks: 已召回的切片。

        Returns:
            增强后的切片列表，顺序与输入一致。没有图谱可用时应原样返回。

        Raises:
            StorageError: 图数据库查询失败。调用方应降级为无图谱上下文，
                而不是让整个问答失败 —— 图谱是增强，不是必需依赖。
        """


class NoopGraphAugmenter(GraphAugmenter):
    """空实现（Null Object 模式）。

    阶段 2~4 的默认实现：原样返回召回结果，`graph_paths` 保持 None。
    这样生成层与前端不需要判断「图谱是否启用」，展示时自然没有关系链。

    阶段 5 启用方式：工厂返回 `Neo4jGraphAugmenter(graph_store)`，
    编排层代码不变。
    """

    def augment(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        return chunks
