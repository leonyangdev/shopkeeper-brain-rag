"""验证给模型的语境与可引用的原文严格分离。

职责：覆盖精排输入、图锚点、租户过滤和异常降级。
在分层中的位置：跨编排层与召回接口的单元测试。
设计要点：用同文异型手册复现真实歧义，不依赖题号、黄金切片或模型权重。
"""

from dataclasses import replace
from unittest.mock import Mock

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.product_scope import ProductScope
from shopkeeper_brain.core.retrieval import GraphEdgeEvidence, GraphPath, RetrievedChunk
from shopkeeper_brain.exceptions import RerankError, StorageError
from shopkeeper_brain.knowledge_graph.augmenter import NoopGraphAugmenter
from shopkeeper_brain.knowledge_graph.entity_linker import EntityLinker
from shopkeeper_brain.pipeline.budget import RetrievalBudget
from shopkeeper_brain.pipeline.factory import build_rag_pipeline
from shopkeeper_brain.pipeline.rag import RAGPipeline
from shopkeeper_brain.rerank.base import BaseReranker
from shopkeeper_brain.retrieval.dense import DenseRetriever
from shopkeeper_brain.retrieval.graph import GraphRetriever
from shopkeeper_brain.storage.base import BaseVectorStore
from shopkeeper_brain.storage.graph_base import BaseGraphStore

_SCOPE = ProductScope(("manual",), ("Product:mx10",), 'doc_id in ["manual"]')
_PATH = GraphPath(
    nodes=("Product:mx10", "Fault:无显示", "Cause:线缆未插紧"),
    relations=("has_fault", "caused_by"),
    evidence=(GraphEdgeEvidence("manual", chunk_ids=("screen",)),),
)


def _chunk(key: str) -> RetrievedChunk:
    return RetrievedChunk(
        key,
        "<table><tr><td>按下<检测></td></tr></table>![面板](https://image/p.jpg)",
        0.2,
        RecallSource.DENSE,
        ChunkMetadata(
            key,
            "manual",
            1,
            file_name="MX10.pdf",
            heading_path="使用说明 > 屏幕检查",
            entity_ids=("Product:mx10", "Fault:无显示"),
            extra={"product_models": '["MX10","MX20"]'},
        ),
    )


def _pipeline(catalog: Mock, reranker: Mock, *disabled: str) -> RAGPipeline:
    """同时经过图和向量两路，验证融合首见对象能找回图谱信号。"""
    dense = Mock()
    dense.source = RecallSource.DENSE
    dense.retrieve.return_value = [_chunk("button"), _chunk("screen")]
    graph = Mock()
    graph.source = RecallSource.GRAPH
    graph.retrieve.return_value = [
        replace(
            _chunk("screen"),
            source=RecallSource.GRAPH,
            graph_paths=(_PATH,),
            graph_support=0.95,
        )
    ]
    return RAGPipeline(
        retrievers={RecallSource.DENSE: dense, RecallSource.GRAPH: graph},
        ablation=AblationConfig(
            enable_query_rewrite=False,
            enable_sparse_recall=False,
            enable_fusion=False,
            enable_graph_recall=True,
            enable_product_scope=True,
            enable_contextual_reranking=True,
        ).with_overrides(disable=disabled),
        tenant_id="north",
        product_catalog=catalog,
        augmenter=NoopGraphAugmenter(),
        reranker=reranker,
        context_top_k=1,
    )


def test_context_is_only_used_for_scoring() -> None:
    """有出处的实体可影响名次，但路径另一端的原因不能被当作本段事实。"""
    catalog = Mock(spec=BaseVectorStore)
    catalog.resolve_product_scope.return_value = _SCOPE
    reranker = Mock(spec=BaseReranker)

    def score(
        query: str, chunks: list[RetrievedChunk], *, top_k: int
    ) -> list[RetrievedChunk]:
        assert query == "MX20 屏幕出问题了"
        assert "无显示" not in chunks[0].text
        passage = chunks[1].text
        assert "MX10 / MX20" in passage
        assert "屏幕检查" in passage and "按下<检测>" in passage
        assert "无显示" in passage and "线缆未插紧" not in passage
        assert "面板" in passage and "https" not in passage and "<td>" not in passage
        return [replace(chunks[1], score=0.91, rank=1), chunks[0]][:top_k]

    reranker.rerank.side_effect = score
    pipeline = _pipeline(catalog, reranker)
    recall = pipeline.recall("MX20 屏幕出问题了", "改写后误提 MX30")
    catalog.resolve_product_scope.assert_called_once_with(
        "MX20 屏幕出问题了", tenant_id="north"
    )
    assert recall.scope == _SCOPE
    ranked = pipeline.rank("MX20 屏幕出问题了", recall)
    assert ranked.contexts[0].text == _chunk("screen").text
    assert ranked.contexts[0].graph_paths == (_PATH,)
    assert ranked.contexts[0].score == 0.91
    assert ranked.contexts[0].rank == 1
    assert ranked.rerank_input_ids == ("button", "screen")
    assert ranked.semantic_ids == ("screen", "button")


def test_disable_scope_and_context_restores_original_inputs() -> None:
    """两个开关同时关闭时，无需查目录，精排器也只收到原文。"""
    catalog = Mock(spec=BaseVectorStore)
    reranker = Mock(spec=BaseReranker)
    reranker.rerank.side_effect = lambda query, chunks, top_k: chunks[:top_k]
    state = _pipeline(
        catalog, reranker, "product_scope", "contextual_reranking"
    ).retrieve("MX20")
    catalog.resolve_product_scope.assert_not_called()
    assert reranker.rerank.call_args.args[1][0].text == _chunk("button").text
    assert state.contexts[0] == _chunk("button")


def test_scope_and_reranker_failures_do_not_leak_scoring_text() -> None:
    """范围不可用时退回全库，精排不可用时保留融合原文和顺序。"""
    catalog = Mock(spec=BaseVectorStore)
    catalog.resolve_product_scope.side_effect = StorageError("目录暂不可读")
    reranker = Mock(spec=BaseReranker)
    reranker.rerank.side_effect = RerankError("模型暂不可用")
    pipeline = _pipeline(catalog, reranker)
    recall = pipeline.recall("MX20", "MX20")
    assert recall.scope is None
    ranked = pipeline.rank("MX20", recall)
    assert not ranked.rerank_applied
    assert ranked.semantic_ids is None
    assert ranked.rerank_input_ids == ("button", "screen")
    assert ranked.contexts[0] == _chunk("button")


def test_alias_reaches_real_product_and_limits_both_stores() -> None:
    """先在图里按出处限定路径，再在正文库求交。两次过滤防止共享节点串手册。"""
    graph = Mock(spec=BaseGraphStore)
    graph.list_entity_names.return_value = []
    graph.query_neighbors.return_value = [_PATH]
    store = Mock(spec=BaseVectorStore)
    store.find_graph_evidence.return_value = [
        replace(_chunk("screen"), source=RecallSource.GRAPH)
    ]
    retriever = GraphRetriever(graph, store, EntityLinker(graph), source_chunk_limit=10)
    results = retriever.retrieve("MX20", 3, scope=_SCOPE, expr="a or b", tenant_id="n")
    assert "Product:mx10" in graph.query_neighbors.call_args.args[0]
    preference = graph.query_neighbors.call_args.kwargs["preference"]
    assert preference.doc_ids == ("manual",)
    assert preference.product_ids == ("Product:mx10", "Product:mx20")
    assert store.find_graph_evidence.call_args.kwargs["expr"] == _SCOPE.combine(
        "a or b"
    )
    assert store.find_graph_evidence.call_args.kwargs["tenant_id"] == "n"
    assert results[0].graph_support == 1.0
    store.find_graph_evidence.return_value = []
    assert retriever.retrieve("MX20", 3, scope=_SCOPE) == []
    store.search_by_entity_ids.assert_not_called()


def test_dense_search_respects_existing_filters() -> None:
    """附加型号范围不能覆盖调用方原有的过滤表达式或租户。"""
    store = Mock(spec=BaseVectorStore)
    store.search_dense.return_value = []
    embedder = Mock()
    embedder.embed_query.return_value.dense_vectors = [(0.1,)]
    retriever = DenseRetriever(embedder, store)
    retriever.retrieve("MX20", 2, tenant_id="north", scope=_SCOPE, expr="a or b")
    store.search_dense.assert_called_once_with(
        (0.1,), 2, tenant_id="north", expr=_SCOPE.combine("a or b")
    )


def test_shared_factory_passes_one_scope_to_all_retrievers() -> None:
    """只覆盖稠密深度时，其余两路须保持配置，目录、图和向量应查看同一手册。"""
    settings = Settings(
        _env_file=None,
        default_tenant_id="north",
        sparse_top_k=17,
        graph_top_k=9,
        graph_retrieval_strategy="provenance",
    )
    vector_store = Mock(spec=BaseVectorStore)
    vector_store.resolve_product_scope.return_value = _SCOPE
    vector_store.search_dense.return_value = [_chunk("button")]
    vector_store.search_sparse.return_value = []
    graph_store = Mock(spec=BaseGraphStore)
    graph_store.list_entity_names.return_value = []
    graph_store.query_neighbors.return_value = []
    embedder = Mock()
    embedder.embed_query.return_value.dense_vectors = ((0.1,),)
    embedder.embed_query.return_value.sparse_vectors = ({7: 0.2},)
    reranker = Mock(spec=BaseReranker)
    pipeline = build_rag_pipeline(
        settings,
        embedder=embedder,
        vector_store=vector_store,
        graph_store=graph_store,
        ablation=AblationConfig(
            enable_query_rewrite=False,
            enable_graph_recall=True,
            enable_product_scope=True,
            enable_sparse_recall=True,
            enable_fusion=False,
        ),
        augmenter=NoopGraphAugmenter(),
        fusion=Mock(),
        reranker=reranker,
        query_rewriter=Mock(),
        hypothetical_document_generator=Mock(),
        budget=RetrievalBudget.for_evaluation(settings, top_k=11),
    )
    state = pipeline.retrieve("MX20")
    vector_store.resolve_product_scope.assert_called_once_with(
        "MX20", tenant_id="north"
    )
    vector_store.search_dense.assert_called_once_with(
        (0.1,), 11, tenant_id="north", expr=_SCOPE.expr
    )
    vector_store.search_sparse.assert_called_once_with(
        {7: 0.2}, 17, tenant_id="north", expr=_SCOPE.expr
    )
    call = graph_store.query_neighbors.call_args
    assert call.kwargs["preference"].doc_ids == _SCOPE.doc_ids
    assert call.kwargs["limit"] == 9
    assert state.scoped_doc_ids == _SCOPE.doc_ids
    # 只有一条候选时未调用模型，不应把它算成一次语义精排名次。
    reranker.rerank.assert_not_called()
    assert state.semantic_chunk_ids is None
    assert not state.rerank_input_chunk_ids
    assert state.contexts == (_chunk("button"),)
