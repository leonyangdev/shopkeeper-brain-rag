"""图谱召回。

职责：把问题链接到图谱实体，做多跳邻域查询，再按实体 ID 回查原始切片。

在分层中的位置：能力层 retrieval 的具体实现，实现 `BaseRetriever` 契约。
它依赖三个抽象：实体链接器、图存储、向量存储；具体实现由组合根注入。

设计要点：
- **为什么图谱召回最终还要回向量库**：图谱只存实体与关系，不存原文。
  LLM 需要的是可引用的段落，而不是 `Fault:g540:e4` 这样的节点 ID。
  索引期回写的 `entity_ids` 字段就是为这一步预留的桥。
- **为什么分数用路径置信度而不是图距离**：图距离只有 1/2 跳两个离散值，
  同跳数的候选无法排序。路径置信度取沿途关系置信度的最小值，能区分
  「模型很确定的关系」与「勉强抽出的关系」。
- **为什么空链接/空路径直接返回空列表而不是报错**：问题里没有图谱认识的
  实体是完全正常的（例如纯自然语言描述），这属于「本路无命中」，
  不是故障。多路召回会把空结果当作正常降级。
- **为什么存储查询失败要抛 `RetrievalError`**：这与「无命中」不同。
  静默返回空会让 Neo4j 故障看起来像「图谱没用」，指标归因会完全错误。
  注册表会捕获单路失败并继续其它路，可用性仍然有保障。
"""

from __future__ import annotations

from dataclasses import replace

from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import GraphPath, RetrievedChunk
from shopkeeper_brain.exceptions import RetrievalError, ShopkeeperBrainError
from shopkeeper_brain.knowledge_graph.entity_linker import EntityLinker
from shopkeeper_brain.retrieval.base import BaseRetriever
from shopkeeper_brain.storage.base import BaseVectorStore
from shopkeeper_brain.storage.graph_base import BaseGraphStore
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class GraphRetriever(BaseRetriever):
    """知识图谱召回。"""

    def __init__(
        self,
        graph_store: BaseGraphStore,
        vector_store: BaseVectorStore,
        entity_linker: EntityLinker,
        *,
        max_hops: int = 2,
        max_paths: int = 50,
        max_paths_per_chunk: int = 3,
    ) -> None:
        """初始化。

        Args:
            graph_store: 图存储，提供多跳邻域查询。
            vector_store: 向量存储，提供按实体 ID 回查切片。
            entity_linker: 把问题映射成实体 ID。
            max_hops: 最大跳数。2 跳足以覆盖「型号 → 故障 → 原因/方案」
                这类最常见的多跳问题；超过 2 跳邻域会迅速膨胀。
            max_paths: 单次查询从图里取回的路径上限。
            max_paths_per_chunk: 每条切片最多保留几条关系链。Prompt 里
                全量塞入会让上下文被关系描述挤占。
        """
        self._graph_store = graph_store
        self._vector_store = vector_store
        self._entity_linker = entity_linker
        self._max_hops = max_hops
        self._max_paths = max_paths
        self._max_paths_per_chunk = max_paths_per_chunk

    @property
    def source(self) -> RecallSource:
        return RecallSource.GRAPH

    def retrieve(
        self,
        query: str,
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
    ) -> list[RetrievedChunk]:
        """用图谱关系链召回候选切片。

        Args:
            query: 用户问题。
            top_k: 返回数量上限。
            tenant_id: 租户过滤，透传给向量存储。
            expr: 额外标量过滤，透传给向量存储。

        Returns:
            按路径置信度降序的候选切片，`graph_paths` 已填充。

        Raises:
            RetrievalError: 图谱查询或按实体回查切片失败。
        """
        if not query.strip() or top_k <= 0:
            return []

        entity_ids = self._entity_linker.link(query)
        if not entity_ids:
            logger.debug("问题未链接到任何图谱实体", query_length=len(query))
            return []

        try:
            paths = self._graph_store.query_neighbors(
                entity_ids,
                hops=self._max_hops,
                limit=self._max_paths,
            )
        except ShopkeeperBrainError as error:
            raise RetrievalError(f"图谱多跳查询失败：{error}") from error
        if not paths:
            return []

        confidence_by_entity, paths_by_entity = _index_paths(paths)
        try:
            chunks = self._vector_store.search_by_entity_ids(
                list(confidence_by_entity),
                # 多取一些候选：同一条路径上的多个实体可能指向同一批切片，
                # 去重后数量会下降，按 top_k 精确取会人为压低召回。
                max(top_k * 3, top_k),
                tenant_id=tenant_id,
                expr=expr,
            )
        except ShopkeeperBrainError as error:
            raise RetrievalError(f"按实体回查切片失败：{error}") from error

        scored: list[RetrievedChunk] = []
        for chunk in chunks:
            matched = [
                entity_id
                for entity_id in chunk.metadata.entity_ids
                if entity_id in confidence_by_entity
            ]
            if not matched:
                continue
            score = max(confidence_by_entity[entity_id] for entity_id in matched)
            chunk_paths = _paths_for_entities(
                matched,
                paths_by_entity,
                limit=self._max_paths_per_chunk,
            )
            scored.append(
                replace(
                    chunk,
                    score=score,
                    source=RecallSource.GRAPH,
                    graph_paths=chunk_paths,
                )
            )

        scored.sort(key=lambda chunk: chunk.score, reverse=True)
        results = [
            replace(chunk, rank=rank)
            for rank, chunk in enumerate(scored[:top_k], start=1)
        ]
        logger.debug(
            "图谱召回完成",
            linked_entities=len(entity_ids),
            paths=len(paths),
            hits=len(results),
        )
        return results


def _index_paths(
    paths: list[GraphPath],
) -> tuple[dict[str, float], dict[str, list[GraphPath]]]:
    """按实体聚合路径置信度与路径列表。

    同一实体可能出现在多条路径上，置信度取最大值：只要有一条高置信度
    路径能到达它，就应该优先召回，而不是被另一条低置信度路径拉低。
    """
    confidence: dict[str, float] = {}
    by_entity: dict[str, list[GraphPath]] = {}
    for path in paths:
        for node in path.nodes:
            confidence[node] = max(confidence.get(node, 0.0), path.confidence)
            by_entity.setdefault(node, []).append(path)
    return confidence, by_entity


def _paths_for_entities(
    entity_ids: list[str],
    paths_by_entity: dict[str, list[GraphPath]],
    *,
    limit: int,
) -> tuple[GraphPath, ...]:
    """取与切片相关的若干条关系链，按节点序列去重。

    去重的原因是同一路径上的多个实体都会命中同一条切片，若不去重，
    Prompt 里会出现三份完全相同的关系链。
    """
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
