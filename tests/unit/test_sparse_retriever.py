"""稀疏召回器的单元测试。

覆盖重点：稀疏输出请求、空词项降级、错误归一化、参数透传。
"""

import pytest

from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.embedding.base import EmbeddingBatch
from shopkeeper_brain.exceptions import EmbeddingError, RetrievalError
from shopkeeper_brain.retrieval.sparse import SparseRetriever


class FakeEmbedder:
    """返回固定稀疏向量的嵌入器替身。"""

    def __init__(self, sparse: dict[int, float] | None = None) -> None:
        self._sparse = sparse if sparse is not None else {1: 0.5, 2: 0.3}
        self.calls: list[tuple[str, bool]] = []

    def embed_query(self, text: str, *, with_sparse: bool = False) -> EmbeddingBatch:
        self.calls.append((text, with_sparse))
        return EmbeddingBatch(
            dense_vectors=((0.1, 0.2),),
            sparse_vectors=(self._sparse,),
        )


class FakeStore:
    """记录调用的稀疏检索存储替身。"""

    def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
        self._chunks = chunks or []
        self.calls: list[dict[str, object]] = []

    def search_sparse(
        self,
        vector: dict[int, float],
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        include_inactive: bool = False,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            {
                "vector": vector,
                "top_k": top_k,
                "tenant_id": tenant_id,
                "expr": expr,
            }
        )
        return self._chunks


def make_chunk() -> RetrievedChunk:
    """构造一条稀疏命中。"""
    return RetrievedChunk(
        chunk_id="chunk-1",
        text="UT196 的故障码",
        score=0.8,
        source=RecallSource.SPARSE,
        metadata=ChunkMetadata(
            chunk_id="chunk-1",
            doc_id="doc-1",
            chunk_index=0,
            file_name="manual.pdf",
            page_no=1,
        ),
        rank=1,
    )


def test_sparse_retriever_requests_sparse_output_and_passes_filters() -> None:
    """查询必须显式请求稀疏输出，租户与过滤条件要透传。"""
    embedder = FakeEmbedder()
    store = FakeStore([make_chunk()])
    retriever = SparseRetriever(embedder, store)  # type: ignore[arg-type]

    chunks = retriever.retrieve(
        "UT196 故障码",
        top_k=5,
        tenant_id="tenant-a",
        expr='doc_type == "manual"',
    )

    assert chunks == [make_chunk()]
    assert embedder.calls == [("UT196 故障码", True)]
    assert store.calls[0]["vector"] == {1: 0.5, 2: 0.3}
    assert store.calls[0]["top_k"] == 5
    assert store.calls[0]["tenant_id"] == "tenant-a"
    assert store.calls[0]["expr"] == 'doc_type == "manual"'


def test_sparse_retriever_skips_when_no_terms() -> None:
    """查询没有有效词项时返回空，不调用存储。"""
    embedder = FakeEmbedder(sparse={})
    store = FakeStore([make_chunk()])
    retriever = SparseRetriever(embedder, store)  # type: ignore[arg-type]

    assert retriever.retrieve("的了吗", top_k=5) == []
    assert store.calls == []


def test_sparse_retriever_skips_blank_query() -> None:
    """空白问题不应浪费一次向量化与检索。"""
    embedder = FakeEmbedder()
    store = FakeStore()
    retriever = SparseRetriever(embedder, store)  # type: ignore[arg-type]

    assert retriever.retrieve("   ", top_k=5) == []
    assert embedder.calls == []


def test_sparse_retriever_normalizes_errors() -> None:
    """向量化失败统一成 RetrievalError，调用方只处理一种异常。"""

    class FailingEmbedder(FakeEmbedder):
        def embed_query(
            self, text: str, *, with_sparse: bool = False
        ) -> EmbeddingBatch:
            raise EmbeddingError("模型挂了")

    retriever = SparseRetriever(FailingEmbedder(), FakeStore())  # type: ignore[arg-type]
    with pytest.raises(RetrievalError, match="稀疏召回失败"):
        retriever.retrieve("问题", top_k=5)
