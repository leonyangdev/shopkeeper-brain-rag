"""检索阶段事件的单元测试。

覆盖重点：`stream_retrieve` 的事件顺序、`retrieve()` 与事件流最终状态一致、
`stream_trace` 在 `generate=False` 时不触碰生成器。这些是检索调试页画布
「按真实进度点亮」的前提 —— 顺序错了，画布就会骗人。
"""

import pytest

from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.exceptions import ConfigError
from shopkeeper_brain.knowledge_graph.augmenter import NoopGraphAugmenter
from shopkeeper_brain.pipeline.rag import (
    ContextsBuilt,
    FusionCompleted,
    GraphAugmented,
    QueryUnderstood,
    RAGPipeline,
    RecallCompleted,
    RerankCompleted,
    RetrievalCompleted,
)
from shopkeeper_brain.retrieval.base import BaseRetriever
from shopkeeper_brain.retrieval.registry import RetrieverRegistry


def make_chunk(chunk_id: str, source: RecallSource) -> RetrievedChunk:
    """构造一条指定来源的召回结果。"""
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=f"{chunk_id} 的内容",
        score=1.0,
        source=source,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id="doc-1",
            chunk_index=0,
            file_name="manual.pdf",
            page_no=1,
        ),
        rank=1,
    )


class FakeRetriever(BaseRetriever):
    """返回固定结果的召回替身。"""

    def __init__(self, source: RecallSource) -> None:
        self._source = source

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
        return [
            make_chunk(f"{self._source}-{index}", self._source)
            for index in range(top_k)
        ]


def build_pipeline() -> RAGPipeline:
    """双路召回、关闭融合与精排的最小流水线。"""
    return RAGPipeline(
        retrievers={
            RecallSource.DENSE: FakeRetriever(RecallSource.DENSE),
            RecallSource.SPARSE: FakeRetriever(RecallSource.SPARSE),
        },
        ablation=AblationConfig(
            enable_dense_recall=True,
            enable_sparse_recall=True,
            enable_graph_recall=False,
            enable_fusion=False,
            enable_rerank=False,
        ),
        augmenter=NoopGraphAugmenter(),
        top_k_by_source={RecallSource.DENSE: 2, RecallSource.SPARSE: 2},
        context_top_k=2,
    )


def test_stream_retrieve_emits_stages_in_fixed_order() -> None:
    """阶段事件顺序固定，前端才能按顺序点亮节点。"""
    events = list(build_pipeline().stream_retrieve("问题", trace_id="t-1"))

    assert isinstance(events[0], QueryUnderstood)
    assert [type(event) for event in events[1:]] == [
        RecallCompleted,
        RecallCompleted,
        FusionCompleted,
        RerankCompleted,
        ContextsBuilt,
        GraphAugmented,
        RetrievalCompleted,
    ]
    assert {event.source for event in events[1:3]} == {
        RecallSource.DENSE,
        RecallSource.SPARSE,
    }


def test_stream_retrieve_reports_degraded_stages() -> None:
    """关闭融合与精排时，事件必须如实标注降级路径而不是伪装成正常。"""
    events = list(build_pipeline().stream_retrieve("问题", trace_id="t-1"))
    fusion = next(event for event in events if isinstance(event, FusionCompleted))
    rerank = next(event for event in events if isinstance(event, RerankCompleted))

    assert fusion.method == "interleave"
    assert rerank.applied is False
    assert rerank.candidates == 0


def test_retrieve_matches_stream_retrieve_final_state() -> None:
    """`retrieve()` 只是消费事件流，最终状态必须与事件流收尾事件一致。"""
    pipeline = build_pipeline()
    state = pipeline.retrieve("问题", trace_id="t-1")
    events = list(pipeline.stream_retrieve("问题", trace_id="t-1"))
    final = events[-1]

    assert isinstance(final, RetrievalCompleted)
    assert final.state.ranked_chunk_ids == state.ranked_chunk_ids
    assert final.state.contexts == state.contexts
    assert list(final.state.recall_results) == list(state.recall_results)


def test_stream_trace_skips_generation_when_disabled() -> None:
    """`generate=False` 时不应要求注入生成器，否则调试页无法零成本跑检索。"""
    events = list(build_pipeline().stream_trace("问题", trace_id="t-1", generate=False))

    assert isinstance(events[-1], RetrievalCompleted)


def test_stream_trace_requires_generator_when_enabled() -> None:
    """`generate=True` 但没有生成器时必须显式报错。"""
    with pytest.raises(ConfigError, match="AnswerGenerator"):
        list(build_pipeline().stream_trace("问题", trace_id="t-1", generate=True))


def test_registry_retrieve_each_yields_every_source_with_timing() -> None:
    """逐路产出必须覆盖所有被要求的来源，并带上非负耗时。"""
    registry = RetrieverRegistry(
        {
            RecallSource.DENSE: FakeRetriever(RecallSource.DENSE),
            RecallSource.SPARSE: FakeRetriever(RecallSource.SPARSE),
        }
    )

    yielded = list(
        registry.retrieve_each(
            "问题",
            {RecallSource.DENSE: 1, RecallSource.SPARSE: 2},
        )
    )

    assert {source for source, _, _ in yielded} == {
        RecallSource.DENSE,
        RecallSource.SPARSE,
    }
    assert all(elapsed_ms >= 0 for _, _, elapsed_ms in yielded)
