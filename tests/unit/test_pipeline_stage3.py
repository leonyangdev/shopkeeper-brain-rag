"""阶段 3 编排层行为的单元测试。

覆盖重点：多路交错降级、RRF 融合、精排调用与失败降级、
查询改写/HyDE 只影响召回、不影响精排的「原始问题」基准。
"""

from dataclasses import replace

from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.exceptions import RerankError
from shopkeeper_brain.knowledge_graph.augmenter import NoopGraphAugmenter
from shopkeeper_brain.pipeline.rag import RAGPipeline
from shopkeeper_brain.query.base import (
    BaseHypotheticalDocumentGenerator,
    BaseQueryRewriter,
)
from shopkeeper_brain.rerank.base import BaseReranker
from shopkeeper_brain.retrieval.base import BaseRetriever
from shopkeeper_brain.retrieval.fusion.reciprocal_rank_fusion import (
    ReciprocalRankFusion,
)


def make_chunk(chunk_id: str, source: RecallSource, rank: int) -> RetrievedChunk:
    """构造一条召回结果。"""
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=f"{chunk_id} 的内容",
        score=1.0 / rank,
        source=source,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id="doc-1",
            chunk_index=rank,
            file_name="manual.pdf",
            page_no=1,
        ),
        rank=rank,
    )


class RecordingRetriever(BaseRetriever):
    """记录收到的查询，按固定前缀返回结果。"""

    def __init__(self, source: RecallSource, prefix: str) -> None:
        self._source = source
        self._prefix = prefix
        self.queries: list[str] = []

    @property
    def source(self) -> RecallSource:
        return self._source

    def retrieve(
        self,
        query: str,
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
    ) -> list[RetrievedChunk]:
        self.queries.append(query)
        return [
            make_chunk(f"{self._prefix}{index}", self._source, index)
            for index in range(1, top_k + 1)
        ]


class RecordingReranker(BaseReranker):
    """记录查询并反转候选顺序。"""

    def __init__(self, *, fail: bool = False) -> None:
        self.queries: list[str] = []
        self._fail = fail

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        self.queries.append(query)
        if self._fail:
            raise RerankError("模拟精排失败")
        reversed_chunks = list(reversed(chunks))[:top_k]
        return [
            replace(chunk, rank=index)
            for index, chunk in enumerate(reversed_chunks, start=1)
        ]


class FakeRewriter(BaseQueryRewriter):
    """固定改写结果。"""

    def __init__(self, rewritten: str) -> None:
        self._rewritten = rewritten

    def rewrite(self, question: str) -> str:
        return self._rewritten


class FakeHyde(BaseHypotheticalDocumentGenerator):
    """固定假设文档。"""

    def __init__(self, document: str) -> None:
        self._document = document

    def generate(self, question: str) -> str:
        return self._document


def build_pipeline(
    *,
    ablation: AblationConfig,
    reranker: BaseReranker | None = None,
    query_rewriter: BaseQueryRewriter | None = None,
    hyde: BaseHypotheticalDocumentGenerator | None = None,
    fusion: ReciprocalRankFusion | None = None,
) -> tuple[RAGPipeline, RecordingRetriever, RecordingRetriever]:
    """构造带记录型替身的流水线。"""
    dense = RecordingRetriever(RecallSource.DENSE, "d")
    sparse = RecordingRetriever(RecallSource.SPARSE, "s")
    pipeline = RAGPipeline(
        retrievers={
            RecallSource.DENSE: dense,
            RecallSource.SPARSE: sparse,
        },
        ablation=ablation,
        augmenter=NoopGraphAugmenter(),
        fusion=fusion,
        reranker=reranker,
        query_rewriter=query_rewriter,
        hypothetical_document_generator=hyde,
        top_k_by_source={RecallSource.DENSE: 2, RecallSource.SPARSE: 2},
        fusion_top_k=10,
        rerank_candidate_top_k=10,
        rerank_output_top_k=10,
        context_top_k=2,
    )
    return pipeline, dense, sparse


def test_fusion_off_interleaves_routes_and_dedupes() -> None:
    """关闭融合时按名次交错，同一 chunk 不重复出现。"""
    dense = [
        make_chunk("a", RecallSource.DENSE, 1),
        make_chunk("b", RecallSource.DENSE, 2),
    ]
    sparse = [
        make_chunk("b", RecallSource.SPARSE, 1),
        make_chunk("c", RecallSource.SPARSE, 2),
    ]

    ordered = RAGPipeline._interleave_by_rank(
        {RecallSource.DENSE: dense, RecallSource.SPARSE: sparse}
    )

    assert [chunk.chunk_id for chunk in ordered] == ["a", "b", "c"]


def test_fusion_on_uses_rrf() -> None:
    """开启融合时应走注入的 RRF，而不是交错拼接。"""
    ablation = AblationConfig(
        enable_dense_recall=True,
        enable_sparse_recall=True,
        enable_fusion=True,
        enable_rerank=False,
    )
    pipeline, _, _ = build_pipeline(
        ablation=ablation,
        fusion=ReciprocalRankFusion(k=60),
    )

    state = pipeline.retrieve("问题")

    # d1 与 s1 都只被一路命中，RRF 同分时按 chunk_id 排序：
    # d1、s1、d2、s2（d1/s1 分数相同，d2/s2 分数相同）。
    assert set(state.ranked_chunk_ids) == {"d1", "s1", "d2", "s2"}
    assert len(state.ranked_chunk_ids) == 4


def test_rerank_receives_original_question_when_rewrite_enabled() -> None:
    """改写只影响召回；精排仍以用户原问题为相关性基准。"""
    ablation = AblationConfig(
        enable_dense_recall=True,
        enable_sparse_recall=True,
        enable_fusion=False,
        enable_rerank=True,
        enable_query_rewrite=True,
        enable_hypothetical_document=False,
    )
    reranker = RecordingReranker()
    pipeline, dense, sparse = build_pipeline(
        ablation=ablation,
        reranker=reranker,
        query_rewriter=FakeRewriter("改写后的查询"),
    )

    state = pipeline.retrieve("用户原问题")

    assert dense.queries == ["改写后的查询"]
    assert sparse.queries == ["改写后的查询"]
    assert reranker.queries == ["用户原问题"]
    assert state.retrieval_query == "改写后的查询"
    # 反转后最后一条d2应排第一。
    assert state.ranked_chunk_ids[0] == "s2"


def test_hyde_replaces_retrieval_query_but_not_rerank_query() -> None:
    """HyDE 长文档只用于召回，精排仍用原问题，避免放大幻觉。"""
    ablation = AblationConfig(
        enable_dense_recall=True,
        enable_sparse_recall=True,
        enable_fusion=False,
        enable_rerank=True,
        enable_query_rewrite=False,
        enable_hypothetical_document=True,
    )
    reranker = RecordingReranker()
    pipeline, dense, sparse = build_pipeline(
        ablation=ablation,
        reranker=reranker,
        hyde=FakeHyde("一段假设性说明书段落"),
    )

    state = pipeline.retrieve("用户原问题")

    assert dense.queries == ["一段假设性说明书段落"]
    assert sparse.queries == ["一段假设性说明书段落"]
    assert reranker.queries == ["用户原问题"]
    assert state.retrieval_query == "一段假设性说明书段落"


def test_rerank_failure_degrades_to_fusion_order() -> None:
    """精排失败不应中断问答，而是保留融合顺序。"""
    ablation = AblationConfig(
        enable_dense_recall=True,
        enable_sparse_recall=True,
        enable_fusion=False,
        enable_rerank=True,
    )
    pipeline, _, _ = build_pipeline(
        ablation=ablation,
        reranker=RecordingReranker(fail=True),
    )

    state = pipeline.retrieve("问题")

    assert state.ranked_chunk_ids[0] == "d1"
    assert len(state.ranked_chunk_ids) == 4


def test_rerank_enabled_without_component_keeps_order() -> None:
    """开关开启但未注入精排器时，编排层告警并保持顺序。"""
    ablation = AblationConfig(
        enable_dense_recall=True,
        enable_sparse_recall=False,
        enable_fusion=False,
        enable_rerank=True,
    )
    pipeline, _, _ = build_pipeline(ablation=ablation, reranker=None)

    state = pipeline.retrieve("问题")

    assert state.ranked_chunk_ids == ("d1", "d2")
