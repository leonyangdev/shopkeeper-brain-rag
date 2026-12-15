"""图谱召回。

职责：把问题链接到图谱实体，做多跳邻域查询，再按实体 ID 回查原始切片。

在分层中的位置：能力层 retrieval 的具体实现，实现 `BaseRetriever` 契约。
它依赖三个抽象：实体链接器、图存储、向量存储；具体实现由组合根注入。

设计要点：
- **为什么图谱召回最终还要回向量库**：图谱只存实体与关系，不存原文。
  LLM 需要的是可引用的段落，而不是 `Fault:g540:e4` 这样的节点 ID。
  索引期回写的 `entity_ids` 字段就是为这一步预留的桥。
- **为什么优先核对边的原文**：型号可能挂在整份手册，只按实体查找会返回无关段落。
  带出处策略按直达切片或同文档引文回查，并将路径置信度与路径名次分开。
- **为什么空链接/空路径直接返回空列表而不是报错**：问题里没有图谱认识的
  实体是完全正常的（例如纯自然语言描述），这属于「本路无命中」，
  不是故障。多路召回会把空结果当作正常降级。
- **为什么存储查询失败要抛 `RetrievalError`**：这与「无命中」不同。
  静默返回空会让 Neo4j 故障看起来像「图谱没用」，指标归因会完全错误。
  注册表会捕获单路失败并继续其它路，可用性仍然有保障。
"""

from __future__ import annotations

import re
from dataclasses import replace

from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.evidence import evidence_hops, evidence_text
from shopkeeper_brain.core.product_scope import ProductScope
from shopkeeper_brain.core.retrieval import (
    GraphEdgeEvidence,
    GraphPath,
    GraphPathPreference,
    RetrievedChunk,
)
from shopkeeper_brain.exceptions import RetrievalError, ShopkeeperBrainError
from shopkeeper_brain.retrieval.base import BaseEntityLinker, BaseRetriever
from shopkeeper_brain.storage.base import BaseVectorStore
from shopkeeper_brain.storage.graph_base import BaseGraphStore
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

_TABLE_OPEN = re.compile(r"<table\b|^\s*\|.*\|", re.I | re.M)
_TABLE_CELL = re.compile(r"</?t[dh]\b|^\s*\|.*\|", re.I | re.M)


class GraphRetriever(BaseRetriever):
    """知识图谱召回。"""

    def __init__(
        self,
        graph_store: BaseGraphStore,
        vector_store: BaseVectorStore,
        entity_linker: BaseEntityLinker,
        *,
        max_hops: int = 2,
        max_paths: int = 50,
        max_paths_per_chunk: int = 3,
        source_chunk_limit: int = 0,
        min_evidence_chars: int = 6,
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
            source_chunk_limit: 证据文档的读取上限。0 使用置信度基线。
            min_evidence_chars: 旧边无切片 ID 时，能作为出处的最短有效引用长度。
        """
        self._graph_store = graph_store
        self._vector_store = vector_store
        self._entity_linker = entity_linker
        self._max_hops = max_hops
        self._max_paths = max_paths
        self._max_paths_per_chunk = max_paths_per_chunk
        self._source_chunk_limit = source_chunk_limit
        self._min_evidence_chars = min_evidence_chars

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
        scope: ProductScope | None = None,
    ) -> list[RetrievedChunk]:
        """用图谱关系链召回候选切片。

        Args:
            query: 用户问题。
            top_k: 返回数量上限。
            tenant_id: 租户过滤，透传给向量存储。
            scope: 用户明确指定的型号范围。缺省时沿用全库检索。
            expr: 额外标量过滤，透传给向量存储。

        Returns:
            出处策略按置信度与路径名次综合排序，旧策略按置信度排序。
            有手册范围但无法核对出处时，出处策略返回空列表。

        Raises:
            RetrievalError: 图谱查询或按实体回查切片失败。
        """
        if not query.strip() or top_k <= 0:
            return []

        entity_ids = self._entity_linker.link(query)
        if scope:
            # 合并手册可能只在主型号下建边。别名只拓展寻路起点，原文仍受
            # 同一组文档 ID 约束，避免共享部件把其他产品的操作步骤带进来。
            entity_ids = list(dict.fromkeys((*scope.product_ids, *entity_ids)))
            expr = scope.combine(expr)
        if not entity_ids:
            logger.debug("问题未链接到任何图谱实体", query_length=len(query))
            return []

        if self._source_chunk_limit:
            try:
                grounded = self._retrieve_grounded(
                    query, entity_ids, top_k, tenant_id, expr, scope
                )
            except ShopkeeperBrainError as error:
                raise RetrievalError(f"按图谱原文出处召回失败：{error}") from error
            # 已指定手册时，找不到原文就让图路退出。仅凭型号反查会把
            # 全文共享的 Product 当成证据，导致图谱贡献被高估。
            if grounded or scope:
                return grounded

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

    def _retrieve_grounded(
        self,
        query: str,
        entity_ids: list[str],
        top_k: int,
        tenant_id: str | None,
        expr: str | None,
        scope: ProductScope | None,
    ) -> list[RetrievedChunk]:
        """按原文出处返回证据切片，型号仅限定搜索范围。"""
        hops = evidence_hops(query)
        products = tuple(
            entity for entity in entity_ids if entity.startswith("Product:")
        )
        focus = [
            entity.rsplit(":", 1)[-1].replace(" ", "")
            for entity in entity_ids
            if entity not in products
        ]
        focus.extend(term for hop in hops for term in hop.terms)
        preference = GraphPathPreference(
            product_ids=products,
            doc_ids=scope.doc_ids if scope else (),
            focus_terms=tuple(
                dict.fromkeys(term.casefold() for term in focus if len(term) > 1)
            ),
            relation_types=tuple(
                dict.fromkeys(kind for hop in hops for kind in hop.relation_types)
            ),
        )
        paths = self._graph_store.query_neighbors(
            entity_ids,
            hops=self._max_hops,
            limit=max(self._max_paths, top_k),
            preference=preference,
        )
        return self._locate_path_evidence(paths, tenant_id, expr)[:top_k]

    def _locate_path_evidence(
        self,
        paths: list[GraphPath],
        tenant_id: str | None,
        expr: str | None = None,
    ) -> list[RetrievedChunk]:
        """按文档内的直达切片或引文定位路径证据，可用于补回漏掉的边。"""
        sources: dict[GraphEdgeEvidence, list[GraphPath]] = {}
        ranks = {path: rank for rank, path in enumerate(paths, 1)}
        for path in paths:
            for evidence in path.evidence:
                if evidence.doc_id and (evidence.quote or evidence.chunk_ids):
                    sources.setdefault(evidence, []).append(path)
        if not sources:
            return []

        # 旧图只存文档和引文，按文档范围还原位置。带直达 ID 的边只读所需切片。
        documents = tuple(
            dict.fromkeys(source.doc_id for source in sources if not source.chunk_ids)
        )
        direct_ids = tuple(
            dict.fromkeys(
                chunk_id for source in sources for chunk_id in source.chunk_ids
            )
        )
        rows = self._vector_store.find_graph_evidence(
            chunk_ids=direct_ids,
            limit=len(direct_ids),
            tenant_id=tenant_id,
            expr=expr,
        )
        for doc_id in documents:
            rows.extend(
                self._vector_store.find_graph_evidence(
                    doc_ids=(doc_id,),
                    limit=self._source_chunk_limit,
                    tenant_id=tenant_id,
                    expr=expr,
                )
            )
        by_doc: dict[str, list[tuple[RetrievedChunk, str]]] = {}
        for row in {item.chunk_id: item for item in rows}.values():
            by_doc.setdefault(row.metadata.doc_id, []).append(
                (row, evidence_text(row.text))
            )

        matched: dict[str, tuple[RetrievedChunk, set[GraphPath]]] = {}
        for source, source_paths in sources.items():
            quote = evidence_text(source.quote)
            for row, normalized in by_doc.get(source.doc_id, ()):
                if row.chunk_id in source.chunk_ids or (
                    len(quote) >= self._min_evidence_chars and quote in normalized
                ):
                    matched.setdefault(row.chunk_id, (row, set()))[1].update(
                        source_paths
                    )

        results = []
        for row, supporting_paths in matched.values():
            ordered = sorted(supporting_paths, key=ranks.__getitem__)
            best = ordered[0]
            support = max(0.0, min(best.confidence, 1.0))
            results.append(
                replace(
                    row,
                    graph_paths=tuple(ordered[: self._max_paths_per_chunk]),
                    graph_support=support,
                    score=support / ranks[best],
                )
            )
        results.sort(key=lambda chunk: (-chunk.score, chunk.chunk_id))
        return [replace(chunk, rank=rank) for rank, chunk in enumerate(results, 1)]

    def complete_evidence(
        self,
        candidates: list[RetrievedChunk],
        *,
        limit: int,
        tenant_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """补齐边指定的切片与被分开的表头，返回原始切片和共同引用的 ID。

        同一文档、同标题的相邻表块才可拼接，章节边界往往意味着新表。
        """
        seeds = [
            chunk
            for chunk in candidates
            if chunk.graph_support > 0 or _table_fragment(chunk)
        ][:limit]
        declared = {
            seed.chunk_id: tuple(
                dict.fromkeys(
                    chunk_id
                    for path in (seed.graph_paths or ())
                    for source in path.evidence
                    if seed.chunk_id in source.chunk_ids
                    and seed.metadata.doc_id == source.doc_id
                    for chunk_id in source.chunk_ids
                    if chunk_id != seed.chunk_id
                )
            )
            for seed in seeds
        }
        neighbors = tuple(
            (seed.metadata.doc_id, seed.metadata.chunk_index - 1)
            for seed in seeds
            if _table_fragment(seed) and seed.metadata.chunk_index > 0
        )
        explicit = tuple(
            dict.fromkeys(chunk_id for group in declared.values() for chunk_id in group)
        )
        rows = self._vector_store.find_graph_evidence(
            neighbors=neighbors,
            chunk_ids=explicit,
            limit=len(neighbors) + len(explicit),
            tenant_id=tenant_id,
        )
        existing = {chunk.chunk_id: chunk for chunk in candidates + rows}
        known_text: dict[str, list[str]] = {}
        for candidate in candidates:
            known_text.setdefault(candidate.metadata.doc_id, []).append(
                evidence_text(candidate.text)
            )

        def source_missing(source: GraphEdgeEvidence) -> bool:
            if source.chunk_ids:
                return any(chunk_id not in existing for chunk_id in source.chunk_ids)
            quote = evidence_text(source.quote)
            return bool(
                source.doc_id
                and len(quote) >= self._min_evidence_chars
                and not any(quote in text for text in known_text.get(source.doc_id, ()))
            )

        paths = list(
            dict.fromkeys(
                path
                for seed in seeds
                if seed.graph_support > 0
                for path in seed.graph_paths or ()
                if len(path.relations) > 1
                and any(source_missing(source) for source in path.evidence)
            )
        )[:limit]
        additions = {
            row.chunk_id: row
            for row in self._locate_path_evidence(paths, tenant_id)
            if row.chunk_id not in existing
        }
        additions = dict(list(additions.items())[:limit])
        for seed in seeds:
            companions = [
                existing[chunk_id]
                for chunk_id in declared[seed.chunk_id]
                if chunk_id in existing
                and existing[chunk_id].metadata.doc_id == seed.metadata.doc_id
            ]
            if _table_fragment(seed) and not companions:
                companions = [
                    row
                    for row in rows
                    if row.metadata.doc_id == seed.metadata.doc_id
                    and row.metadata.heading_path == seed.metadata.heading_path
                    and row.metadata.chunk_index + 1 == seed.metadata.chunk_index
                    and _TABLE_OPEN.search(row.text)
                ]
            if companions:
                group = tuple(
                    row.chunk_id
                    for row in sorted(
                        [seed, *companions], key=lambda item: item.metadata.chunk_index
                    )
                )
                additions[seed.chunk_id] = replace(seed, evidence_group=group)
                for companion in companions:
                    additions.setdefault(companion.chunk_id, companion)
        return list(additions.values())


def _table_fragment(chunk: RetrievedChunk) -> bool:
    """表格只有单元格没有起始标签时，优先寻找同小节的表头。"""
    return bool(_TABLE_CELL.search(chunk.text) and not _TABLE_OPEN.search(chunk.text))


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
