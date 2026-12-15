"""固定上下文预算内的图谱证据选择。

职责：为复合问题优先保留各主题的出处，再寻找能补充同一主题的新事实。
在分层中的位置：检索生成流水线的排序步骤，不查询数据库，也不重新调用模型。
设计要点：Product 在整本手册上重复出现，不能证明两段正文在讨论同一件事。
只有来自已定位路径、同时挂在切片上的非产品实体，才有资格引出补充段落。
"""

from dataclasses import replace

from shopkeeper_brain.core.evidence import EvidenceHop, evidence_text
from shopkeeper_brain.core.retrieval import RetrievedChunk


def _name(node: str) -> str:
    """故障实体可含型号前缀，只用最后一段与原文比对。"""
    return evidence_text(node.rsplit(":", 1)[-1])


def _explicit_topics(
    question: str, anchors: dict[str, set[str]]
) -> list[tuple[str, ...]]:
    """无领域拆解规则时，只接受问题原文明示的实体，避免臆测用户要问的步骤。"""
    query = evidence_text(question)
    names = {_name(node) for nodes in anchors.values() for node in nodes}
    matches = {name for name in names if name and name in query}
    # 「电源」和「电源适配器」不能算两跳。按题面先后稳定排列，不依赖集合顺序。
    longest = [
        name
        for name in matches
        if not any(name != other and name in other for other in matches)
    ]
    return [
        (name,) for name in sorted(longest, key=lambda item: (query.index(item), item))
    ]


def _bridges(
    chunk: RetrievedChunk, terms: tuple[str, ...], nodes: set[str]
) -> set[tuple[str, str]]:
    """要求主题词同时出现在正文和实体名中，避免把只在标签出现的词当证据。"""
    body = evidence_text(chunk.text)
    return {
        (node.partition(":")[0], term)
        for term in terms
        if term and term in body
        for node in nodes
        if term in _name(node)
    }


def graph_coverage_order(
    question: str,
    hops: tuple[EvidenceHop, ...],
    ordered: list[RetrievedChunk],
    *,
    limit: int,
    hop_evidence: tuple[RetrievedChunk, ...] = (),
) -> list[RetrievedChunk]:
    """先覆盖不同主题，再为各主题寻找同文档、同实体类型的补充证据。

    Args:
        question: 用户原问题。没有已识别的证据需求时，仅按明示的图实体选段。
        hops: 已识别的子问题。沿用召回时的主题词，避免排序另猜一套需求。
        ordered: 截断前的排序，已选的子问题证据位于开头。
        limit: 最终上下文上限，成组证据按实际切片数占用预算。
        hop_evidence: 按跳精排已经核实的证据，扩展时不挤掉其中任何一段。

    Returns:
        重新编号的完整候选列表。没有多个可靠主题时沿用原顺序。
        候选分数保留精排值，避免人为抬高自修正节点看到的置信度。

    Raises:
        无。空输入、缺图或缺原文都不会触发额外查询。
    """
    if len(ordered) <= 1 or limit <= 1:
        return ordered
    # 按跳精排已经比较过同主题的候选。仅从胜出的段落扩展，避免低分路径
    # 依靠「原因」「取出」之类的通用词，反过来挤掉更具体的操作步骤。
    candidates = hop_evidence or ordered
    anchors = {chunk.chunk_id: set(chunk.grounded_entity_ids) for chunk in candidates}
    topics = (
        [tuple(map(evidence_text, hop.terms)) for hop in hops]
        if hops
        else _explicit_topics(question, anchors)
    )
    if len(topics) < 2:
        return ordered

    by_id = {chunk.chunk_id: chunk for chunk in ordered}
    selected = {chunk.chunk_id: chunk for chunk in hop_evidence}

    def include(chunk: RetrievedChunk) -> bool:
        """跳过已用过的证据组，避免前后两块重复引用同一个表头。"""
        group = chunk.evidence_group or (chunk.chunk_id,)
        if len(selected) + len(group) > limit or any(
            item in selected or item not in by_id for item in group
        ):
            return False
        selected.update((item, by_id[item]) for item in group)
        return True

    # 第一轮只看已核实的路径。多个主题指向同一切片时只占一个位置。
    seeds = []
    for terms in topics:
        for chunk in candidates:
            nodes = anchors[chunk.chunk_id]
            if nodes and (links := _bridges(chunk, terms, nodes)):
                seeds.append((chunk, terms, links))
                break
    if len(seeds) < 2:
        return ordered
    # 语义首位可能提供了图谱中没有的操作前提，保留它可约束图谱噪声。
    if not selected:
        include(ordered[0])
    for seed, _, _ in seeds:
        include(seed)

    # 第二轮只扩一层。新事实可能只被挂成实体，尚未建边。它必须有自己的
    # 原文和实体标签，不继承起点的路径、来源或置信度，也不计为图路直接命中。
    for seed, terms, links in seeds:
        if len(selected) >= limit:
            break
        if seed.chunk_id not in selected:
            continue
        for chunk in ordered:
            if (
                chunk.metadata.doc_id != seed.metadata.doc_id
                or chunk.chunk_id in selected
            ):
                continue
            new_nodes = set(chunk.metadata.entity_ids) - set(seed.metadata.entity_ids)
            if (
                new_nodes
                and links & _bridges(chunk, terms, new_nodes)
                and include(chunk)
            ):
                break

    tail = [chunk for chunk in ordered if chunk.chunk_id not in selected]
    return [
        replace(chunk, rank=rank)
        for rank, chunk in enumerate([*selected.values(), *tail], start=1)
    ]
