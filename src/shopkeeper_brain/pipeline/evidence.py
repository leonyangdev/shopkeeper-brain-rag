"""多跳证据的排序与上下文选择。

职责：在相同候选池里比较每跳相关性、合并有出处的图信号，并选出相互补充的证据。
在分层中的位置：检索流水线的编排逻辑。精排模型仍由 BaseReranker 注入。
设计要点：原文和打分文本分开。表头拼到表行仅用于打分，答案仍引用实际切片。
"""

from dataclasses import replace

from shopkeeper_brain.core.evidence import EvidenceHop, evidence_text
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.pipeline.contextual_reranking import rerank_in_context
from shopkeeper_brain.rerank.base import BaseReranker


def merge_candidates(
    original: list[RetrievedChunk], additions: list[RetrievedChunk]
) -> list[RetrievedChunk]:
    """合并候选并保留首见顺序，同时补回图路径和共同引用信息。"""
    by_id = {chunk.chunk_id: chunk for chunk in original}
    for chunk in additions:
        previous = by_id.get(chunk.chunk_id)
        if previous is None:
            by_id[chunk.chunk_id] = chunk
        elif chunk.graph_paths or chunk.evidence_group:
            paths = tuple(
                dict.fromkeys((previous.graph_paths or ()) + (chunk.graph_paths or ()))
            )
            by_id[chunk.chunk_id] = replace(
                previous,
                graph_paths=paths or None,
                graph_support=max(previous.graph_support, chunk.graph_support),
                evidence_group=chunk.evidence_group or previous.evidence_group,
            )
    return list(by_id.values())


def scoring_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """给拆开的表格加上表头语境。组不完整时只使用各自的原文。"""
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    return [
        replace(
            chunk, text="\n".join(by_id[item].text for item in chunk.evidence_group)
        )
        if chunk.evidence_group and all(item in by_id for item in chunk.evidence_group)
        else chunk
        for chunk in chunks
    ]


def graph_score_fusion(
    ordered: list[RetrievedChunk], weight: float
) -> list[RetrievedChunk]:
    """融合语义名次百分位和有出处的图分，避免混用 RRF、BGE 与抽取置信度。"""
    denominator = max(len(ordered) - 1, 1)
    scored = [
        (1 - index / denominator + weight * chunk.graph_support, index, chunk)
        for index, chunk in enumerate(ordered)
    ]
    return [
        replace(chunk, score=score)
        for score, _, chunk in sorted(scored, key=lambda item: (-item[0], item[1]))
    ]


def select_hop_evidence(
    hops: tuple[EvidenceHop, ...],
    ordered: list[RetrievedChunk],
    reranker: BaseReranker,
    *,
    pool_size: int,
    context_limit: int,
    contextual: bool = False,
) -> list[RetrievedChunk]:
    """按子问题精排并返回每跳选中的原文，单独保留这批结果供后续排序保护。

    Args:
        hops: 按题面顺序排列的检索需求。
        ordered: 整题排序后的候选，可能包含共同引用的证据组。
        reranker: 与整题打分共用的精排器。
        pool_size: 每跳送入模型的候选上限。
        context_limit: 最终允许引用的切片数，组内每一段都消耗一个位置。
        contextual: 是否为打分副本补充型号、章节和图谱信息。

    Returns:
        每跳最相关的完整证据组，按切片去重。未入选的候选由调用方补回。

    Raises:
        RerankError: 子问题打分失败，由编排层保留整题排序。
    """
    originals = {chunk.chunk_id: chunk for chunk in ordered}
    scoring = scoring_chunks(ordered)
    selected: dict[str, RetrievedChunk] = {}
    for hop in hops:
        relevant = [chunk for chunk in scoring if _supports_hop(hop, chunk)]
        # 全局排在后面的图证据仍应被局部打分。组优先可使表头和数值同读。
        relevant.sort(
            key=lambda chunk: (not bool(chunk.evidence_group), chunk.graph_support <= 0)
        )
        if not relevant:
            continue
        pool = relevant[:pool_size]
        ranked = (
            rerank_in_context(reranker, hop.query, pool, top_k=pool_size)
            if contextual
            else reranker.rerank(hop.query, pool, top_k=pool_size)
        )
        for result in ranked:
            original = originals[result.chunk_id]
            group = original.evidence_group or (original.chunk_id,)
            missing = tuple(item for item in group if item not in selected)
            if len(selected) + len(missing) <= context_limit and all(
                item in originals for item in missing
            ):
                selected.update((item, originals[item]) for item in missing)
                break
    return list(selected.values())


def complete_context(ordered: list[RetrievedChunk], limit: int) -> list[RetrievedChunk]:
    """让已选中的证据组在上下文中保持完整，并遵守固定预算。"""
    by_id = {chunk.chunk_id: chunk for chunk in ordered}
    selected: dict[str, RetrievedChunk] = {}
    for chunk in ordered:
        if len(selected) >= limit:
            break
        group = chunk.evidence_group or (chunk.chunk_id,)
        missing = tuple(item for item in group if item not in selected)
        if len(selected) + len(missing) <= limit and all(
            item in by_id for item in missing
        ):
            selected.update((item, by_id[item]) for item in missing)
    return list(selected.values())


def missing_hops(
    hops: tuple[EvidenceHop, ...], context: list[RetrievedChunk]
) -> tuple[EvidenceHop, ...]:
    """只用实际可读证据判断缺口，链接到型号本身不构成覆盖。"""
    scoring = scoring_chunks(context)
    present = {chunk.chunk_id for chunk in context}
    return tuple(
        hop
        for hop in hops
        if not any(
            all(item in present for item in chunk.evidence_group)
            and _supports_hop(hop, chunk)
            for chunk in scoring
        )
    )


def _supports_hop(hop: EvidenceHop, chunk: RetrievedChunk) -> bool:
    if not hop.matches(chunk.text):
        return False
    if not hop.model_terms:
        return True
    known = [chunk.metadata.file_name, chunk.metadata.extra.get("product_models", "")]
    known.extend(
        item for item in chunk.metadata.entity_ids if item.startswith("Product:")
    )
    if chunk.graph_support > 0:
        known.extend(
            node
            for path in chunk.graph_paths or ()
            for node in path.nodes
            if node.startswith("Product:")
        )
    scope = evidence_text(" ".join(known))
    return any(evidence_text(model) in scope for model in hop.model_terms)


def bridge_query(hop: EvidenceHop, context: list[RetrievedChunk]) -> str:
    """复用已定位证据的具体实体作为下一次补查的桥，限制为一个实体。"""
    for chunk in context:
        if chunk.graph_support <= 0:
            continue
        for path in chunk.graph_paths or ():
            for node in reversed(path.nodes):
                kind, _, name = node.partition(":")
                if (
                    kind in {"Component", "Fault", "Cause"}
                    and name
                    and name not in hop.query
                ):
                    return f"{hop.query} {name}"
    return hop.query
