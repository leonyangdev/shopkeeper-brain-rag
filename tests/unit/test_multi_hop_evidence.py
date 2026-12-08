"""回归测试多跳证据进入前五、表格成组及补查边界。"""

from dataclasses import replace

from pytest import MonkeyPatch

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.chunk import Chunk, ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.evidence import EvidenceBudget
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.knowledge_graph import factory
from shopkeeper_brain.knowledge_graph.augmenter import NoopGraphAugmenter
from shopkeeper_brain.knowledge_graph.rule_extractor import RuleEntityExtractor
from shopkeeper_brain.pipeline.evidence import complete_context, graph_score_fusion
from shopkeeper_brain.pipeline.rag import RAGPipeline
from shopkeeper_brain.rerank.base import BaseReranker
from shopkeeper_brain.retrieval.base import BaseRetriever
from shopkeeper_brain.storage.null_graph_store import NullGraphStore

_QUESTION = "UT71 系列哪款能保存 500 条数据，怎么把记录导入电脑？"
_BUDGET = EvidenceBudget(8, 16, 6, 2, 8, 0.10)


def _chunk(
    chunk_id: str, text: str, *, file_name: str = "UT71系列说明书.pdf"
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id,
        text,
        1.0,
        RecallSource.GRAPH,
        ChunkMetadata(chunk_id, "manual", 0, file_name),
    )


class _Graph(BaseRetriever):
    """记录每次查询与候选预算，复现初次缺失导出步骤的情况。"""

    def __init__(self, *, gap: bool = False) -> None:
        self.gap = gap
        self.calls: list[tuple[str, int, str | None]] = []
        self.capacity = _chunk("capacity", "数据存储 9999")
        self.export = _chunk("export", "回读记录，按 SEND 向电脑发送。")
        self.header = _chunk("header", "功能 | UT71A | UT71D")
        self.other_manual = _chunk(
            "wrong", "回读记录，向电脑发送。", file_name="UT196.pdf"
        )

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
        self.calls.append((query, top_k, tenant_id))
        if "导出状态" in query:
            return [self.export]
        clutter = [_chunk(f"unrelated-{i}", "外观和开箱清单") for i in range(5)]
        return [self.capacity, self.other_manual, *clutter] + (
            [] if self.gap else [self.export]
        )

    def complete_evidence(
        self,
        candidates: list[RetrievedChunk],
        *,
        limit: int,
        tenant_id: str | None = None,
    ) -> list[RetrievedChunk]:
        return [
            self.header,
            replace(self.capacity, evidence_group=("header", "capacity")),
        ]


class _Reranker(BaseReranker):
    """全题语义排序把导出段放在最后，子问题精排时才能靠前。"""

    def __init__(self) -> None:
        self.saw_joined_table = False

    def rerank(
        self, query: str, chunks: list[RetrievedChunk], *, top_k: int = 5
    ) -> list[RetrievedChunk]:
        if "存储容量" in query:
            self.saw_joined_table = any(
                "UT71D\n数据存储 9999" in chunk.text for chunk in chunks
            )
        return sorted(chunks, key=lambda chunk: chunk.chunk_id == "export")[:top_k]


def _pipeline(graph: _Graph, reranker: _Reranker, *switches: str) -> RAGPipeline:
    return RAGPipeline(
        retrievers={RecallSource.GRAPH: graph},
        ablation=AblationConfig(
            enable_dense_recall=False,
            enable_sparse_recall=False,
            enable_query_rewrite=False,
            enable_graph_recall=True,
        ).with_overrides(enable=switches),
        augmenter=NoopGraphAugmenter(),
        reranker=reranker,
        evidence_budget=_BUDGET,
        top_k_by_source={RecallSource.GRAPH: 20},
        context_top_k=5,
        tenant_id="tenant-x",
    )


def test_hop_ranking_keeps_export_and_uses_table_header_only_for_scoring() -> None:
    """候选相同，新策略能将另一跳提入前五，且引用保持原始切片。"""
    graph, reranker = _Graph(), _Reranker()
    baseline = _pipeline(graph, reranker).retrieve(_QUESTION)
    assert "export" not in {chunk.chunk_id for chunk in baseline.contexts}
    result = _pipeline(
        graph, reranker, "hop_aware_reranking", "evidence_completion"
    ).retrieve(_QUESTION)
    assert [chunk.chunk_id for chunk in result.contexts[:3]] == [
        "header",
        "capacity",
        "export",
    ]
    assert result.contexts[1].text == "数据存储 9999"
    assert reranker.saw_joined_table
    assert result.evidence_covered_hops == 2


def test_iterative_retrieval_runs_only_for_gap_and_preserves_tenant() -> None:
    """另一台设备的导出段不能填补当前型号的缺口。"""
    graph = _Graph(gap=True)
    result = _pipeline(
        graph, _Reranker(), "hop_aware_reranking", "iterative_retrieval"
    ).retrieve(_QUESTION)
    assert len(graph.calls) == 2
    assert graph.calls[1][1:] == (6, "tenant-x")
    assert result.evidence_iteration_queries == 1
    assert "export" in {chunk.chunk_id for chunk in result.contexts}


def test_dynamic_k_only_expands_candidate_budget() -> None:
    """动态候选预算可以单独启用，最终上下文上限仍是五块。"""
    graph = _Graph()
    result = _pipeline(graph, _Reranker(), "dynamic_top_k").retrieve(_QUESTION)
    assert graph.calls == [(_QUESTION, 28, "tenant-x")]
    assert len(result.contexts) == 5


def test_context_does_not_insert_an_incomplete_group_to_fill_a_slot() -> None:
    """表头和数据行超出剩余预算时，不把其中一段当成完整证据。"""
    first = _chunk("first", "独立证据")
    header = replace(_chunk("header", "表头"), evidence_group=("header", "row"))
    row = replace(_chunk("row", "表身"), evidence_group=("header", "row"))
    assert complete_context([first, header, row], 2) == [first]


def test_graph_fusion_only_rewards_grounded_signal() -> None:
    """图路来源本身没有提权，有出处的支持信号才改变相近名次。"""
    first, second = _chunk("first", "型号"), _chunk("second", "容量")
    assert graph_score_fusion([first, second], 0.10)[0].chunk_id == "first"
    ordered = graph_score_fusion([first, replace(second, graph_support=1.0)], 1.0)
    assert ordered[0].chunk_id == "first"
    assert ordered[0].score == ordered[1].score


def test_rule_extractor_records_model_table_header_and_data_row() -> None:
    """按型号列对齐数据，保留拆开的表头出处。"""
    chunks = [
        Chunk(
            text,
            ChunkMetadata(
                f"chunk-{index}", "manual", index, "UT71系列.pdf", heading_path="对照表"
            ),
        )
        for index, text in enumerate(
            (
                "<table><tr><td>功能</td><td>UT71A</td><td>UT71D</td></tr>",
                "<tr><td>数据存储</td><td>100</td><td>9999</td></tr></table>",
            )
        )
    ]
    _, second = RuleEntityExtractor().extract_batch(chunks)
    assert any(
        edge.source_id == "Product:ut71d"
        and edge.target_id == "Feature:数据存储 9999"
        and edge.properties["chunk_id"] == "chunk-1"
        and edge.properties["context_chunk_id"] == "chunk-0"
        for edge in second.relations
    )


def test_graph_indexing_defaults_to_rules_without_constructing_llm(
    monkeypatch: MonkeyPatch,
) -> None:
    """环境中留有历史模型名也不能意外消耗抽取额度。"""

    def unexpected_llm(*_args: object) -> None:
        raise AssertionError("本地规则抽取不需要构造 LLM")

    monkeypatch.setattr(factory, "_build_llm_extractor", unexpected_llm)
    monkeypatch.setattr(factory, "get_graph_store", lambda _: NullGraphStore())
    configured = Settings(
        _env_file=None, neo4j_enabled=True, graph_extract_model="unused"
    )
    extractor = factory.get_entity_extractor(configured)
    chunk = Chunk(
        "故障码 E4：堵塞。", ChunkMetadata("chunk", "doc", 0, "UT71说明书.pdf")
    )
    assert extractor.extract(chunk).relations
