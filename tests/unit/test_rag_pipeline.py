"""召回注册表与 RAG 流水线的单元测试。

覆盖重点：N 路注册与并行执行、单路失败降级、开关选择、RAGState 预留字段。
这些行为是阶段 3 增加稀疏召回、阶段 5 增加图谱召回时不改编排层的前提。
"""

import pytest

from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.exceptions import ConfigError, RetrievalError
from shopkeeper_brain.knowledge_graph.augmenter import NoopGraphAugmenter
from shopkeeper_brain.pipeline.rag import RAGPipeline, RAGState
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
    )


class FakeRetriever(BaseRetriever):
    """返回固定结果的召回替身。"""

    def __init__(self, source: RecallSource, *, fail: bool = False) -> None:
        self._source = source
        self._fail = fail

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
        if self._fail:
            raise RetrievalError("模拟召回失败")
        return [
            make_chunk(f"{self._source}-{index}", self._source)
            for index in range(top_k)
        ]


def test_registry_parallel_results_are_keyed_by_source() -> None:
    """并行完成后结果必须按来源归位，不能依赖完成顺序。"""
    registry = RetrieverRegistry(
        {
            RecallSource.DENSE: FakeRetriever(RecallSource.DENSE),
            RecallSource.SPARSE: FakeRetriever(RecallSource.SPARSE),
        }
    )
    results = registry.retrieve_all(
        "问题",
        {RecallSource.DENSE: 2, RecallSource.SPARSE: 3},
    )

    assert [chunk.source for chunk in results[RecallSource.DENSE]] == [
        RecallSource.DENSE,
        RecallSource.DENSE,
    ]
    assert len(results[RecallSource.SPARSE]) == 3


def test_registry_degrades_when_one_source_fails() -> None:
    """某一路失败时保留其它路结果，不中断整个问答。"""
    registry = RetrieverRegistry(
        {
            RecallSource.DENSE: FakeRetriever(RecallSource.DENSE),
            RecallSource.SPARSE: FakeRetriever(RecallSource.SPARSE, fail=True),
        }
    )
    results = registry.retrieve_all(
        "问题",
        {RecallSource.DENSE: 1, RecallSource.SPARSE: 1},
    )

    assert len(results[RecallSource.DENSE]) == 1
    assert results[RecallSource.SPARSE] == []


def test_registry_raises_when_all_sources_fail() -> None:
    """所有路都失败说明系统不可用，必须显式报错。"""
    registry = RetrieverRegistry(
        {
            RecallSource.DENSE: FakeRetriever(RecallSource.DENSE, fail=True),
            RecallSource.SPARSE: FakeRetriever(RecallSource.SPARSE, fail=True),
        }
    )
    with pytest.raises(RetrievalError):
        registry.retrieve_all(
            "问题",
            {RecallSource.DENSE: 1, RecallSource.SPARSE: 1},
        )


def test_registry_rejects_source_mismatch() -> None:
    """实现返回的 source 与注册键不一致时，融合与评测都会归因错误。"""
    registry = RetrieverRegistry(
        {RecallSource.DENSE: FakeRetriever(RecallSource.DENSE)}
    )
    with pytest.raises(ConfigError):
        registry.retrieve_all("问题", {RecallSource.SPARSE: 1})


def test_registry_rejects_mismatched_declared_source() -> None:
    """声明的 source 与注册键不同，属于装配错误，应在构造时拦截。"""
    with pytest.raises(ConfigError):
        RetrieverRegistry({RecallSource.DENSE: FakeRetriever(RecallSource.SPARSE)})


def test_rag_state_graph_context_defaults_to_empty() -> None:
    """阶段 2 验收项：RAGState.graph_context 存在且默认为空。"""
    state = RAGState(trace_id="t", question="q")
    assert state.graph_context == ()
    assert state.answer is None


def test_pipeline_retrieve_uses_only_enabled_sources() -> None:
    """开关关闭的路不应被执行。"""
    ablation = AblationConfig(
        enable_dense_recall=True,
        enable_sparse_recall=False,
        enable_graph_recall=False,
    )
    pipeline = RAGPipeline(
        retrievers={
            RecallSource.DENSE: FakeRetriever(RecallSource.DENSE),
            RecallSource.SPARSE: FakeRetriever(RecallSource.SPARSE),
        },
        ablation=ablation,
        augmenter=NoopGraphAugmenter(),
        top_k_by_source={RecallSource.DENSE: 3, RecallSource.SPARSE: 3},
        context_top_k=2,
    )
    state = pipeline.retrieve("问题")

    assert set(state.recall_results) == {RecallSource.DENSE}
    assert state.ranked_chunk_ids == ("dense-0", "dense-1", "dense-2")
    assert [chunk.chunk_id for chunk in state.contexts] == ["dense-0", "dense-1"]


def test_pipeline_requires_generator_for_ask() -> None:
    """只做检索的流水线不应假装能回答。"""
    pipeline = RAGPipeline(
        retrievers={RecallSource.DENSE: FakeRetriever(RecallSource.DENSE)},
        ablation=AblationConfig(
            enable_dense_recall=True,
            enable_sparse_recall=False,
            enable_graph_recall=False,
        ),
        augmenter=NoopGraphAugmenter(),
        top_k_by_source={RecallSource.DENSE: 1},
    )
    with pytest.raises(ConfigError, match="AnswerGenerator"):
        pipeline.ask("问题")
