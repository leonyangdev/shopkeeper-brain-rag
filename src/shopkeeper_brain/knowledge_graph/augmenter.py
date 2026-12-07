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
from dataclasses import replace

from shopkeeper_brain.core.retrieval import GraphPath, RetrievedChunk
from shopkeeper_brain.knowledge_graph.entity_linker import EntityLinker
from shopkeeper_brain.storage.graph_base import BaseGraphStore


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


class Neo4jGraphAugmenter(GraphAugmenter):
    """基于 Neo4j 的图谱上下文增强。

    阶段 5 的真实实现。它不改变切片顺序，只给切片附加 `graph_paths`，
    让生成阶段可以解释「为什么这样推断」。
    """

    def __init__(
        self,
        graph_store: BaseGraphStore,
        entity_linker: EntityLinker,
        *,
        max_hops: int = 2,
        max_paths: int = 50,
        max_paths_per_chunk: int = 3,
    ) -> None:
        """初始化。

        Args:
            graph_store: 图存储。
            entity_linker: 实体链接器。查询链接不到实体时，回退到
                切片自带的 `entity_ids` —— 这些 ID 是索引期写入的，
                同样能作为多跳查询的起点。
            max_hops: 最大跳数，应与图谱召回保持一致。
            max_paths: 单次多跳查询的路径上限。
            max_paths_per_chunk: 每条切片最多附加几条关系链。
        """
        self._graph_store = graph_store
        self._entity_linker = entity_linker
        self._max_hops = max_hops
        self._max_paths = max_paths
        self._max_paths_per_chunk = max_paths_per_chunk

    def augment(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """给切片附加关系链。

        Args:
            query: 用户问题。
            chunks: 已召回的切片。

        Returns:
            新的切片列表，顺序不变。无可用实体或无路径时原样返回。

        Raises:
            StorageError: 图谱查询失败。编排层会捕获并降级。
        """
        if not chunks:
            return chunks

        entity_ids: list[str] = []
        seen: set[str] = set()
        for entity_id in self._entity_linker.link(query):
            _add_unique(entity_ids, seen, entity_id)
        # 查询链接不到中文术语时，切片自身的 entity_ids 仍能提供起点。
        for chunk in chunks:
            for entity_id in chunk.metadata.entity_ids:
                _add_unique(entity_ids, seen, entity_id)
        if not entity_ids:
            return chunks

        paths = self._graph_store.query_neighbors(
            entity_ids,
            hops=self._max_hops,
            limit=self._max_paths,
        )
        if not paths:
            return chunks

        paths_by_entity: dict[str, list[GraphPath]] = {}
        for path in paths:
            for node in path.nodes:
                paths_by_entity.setdefault(node, []).append(path)

        augmented: list[RetrievedChunk] = []
        for chunk in chunks:
            matched = [
                entity_id
                for entity_id in chunk.metadata.entity_ids
                if entity_id in paths_by_entity
            ]
            chunk_paths = _merge_paths(
                chunk.graph_paths or (),
                _paths_for_entities(
                    matched,
                    paths_by_entity,
                    limit=self._max_paths_per_chunk,
                ),
            )
            if not chunk_paths:
                augmented.append(chunk)
                continue
            augmented.append(replace(chunk, graph_paths=chunk_paths))
        return augmented


def _add_unique(values: list[str], seen: set[str], value: str) -> None:
    """按出现顺序去重追加。"""
    if value and value not in seen:
        seen.add(value)
        values.append(value)


def _paths_for_entities(
    entity_ids: list[str],
    paths_by_entity: dict[str, list[GraphPath]],
    *,
    limit: int,
) -> tuple[GraphPath, ...]:
    """取与实体相关的关系链，按节点序列去重。"""
    collected: list[GraphPath] = []
    seen: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    for entity_id in entity_ids:
        for path in paths_by_entity.get(entity_id, []):
            key = (path.nodes, path.relations)
            if key in seen:
                continue
            seen.add(key)
            collected.append(path)
            if len(collected) >= limit:
                return tuple(collected)
    return tuple(collected)


def _merge_paths(
    existing: tuple[GraphPath, ...],
    added: tuple[GraphPath, ...],
) -> tuple[GraphPath, ...]:
    """合并两批关系链并去重。

    图谱召回的结果可能已经带了关系链（它本身就是从图谱来的），
    增强时不能把它们丢掉，也不能重复追加。
    """
    merged: list[GraphPath] = []
    seen: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    for path in (*existing, *added):
        key = (path.nodes, path.relations)
        if key in seen:
            continue
        seen.add(key)
        merged.append(path)
    return tuple(merged)
