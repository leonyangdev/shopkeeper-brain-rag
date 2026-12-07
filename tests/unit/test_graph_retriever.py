"""图谱召回的单元测试。

覆盖重点：实体链接 → 多跳查询 → 按实体回查切片的串联、置信度排序、
关系链附加与存储故障的显式抛出。用替身替代 Neo4j 与 Milvus。
"""

from __future__ import annotations

from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import GraphPath, RetrievedChunk
from shopkeeper_brain.exceptions import RetrievalError, StorageError
from shopkeeper_brain.knowledge_graph.entity_linker import EntityLinker
from shopkeeper_brain.retrieval.graph import GraphRetriever


class _FakeGraphStore:
    """返回预置路径的图存储替身。"""

    def __init__(
        self,
        paths: list[GraphPath],
        *,
        fail: bool = False,
    ) -> None:
        self._paths = paths
        self._fail = fail
        self.queries: list[list[str]] = []

    def list_entity_names(self, limit: int = 5000) -> list[tuple[str, str]]:
        return []

    def query_neighbors(
        self,
        entity_ids: list[str],
        hops: int = 1,
        limit: int = 50,
    ) -> list[GraphPath]:
        self.queries.append(list(entity_ids))
        if self._fail:
            raise StorageError("neo4j down")
        return self._paths


class _FakeVectorStore:
    """按实体返回预置切片的向量存储替身。"""

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.requested: list[list[str]] = []

    def search_by_entity_ids(
        self,
        entity_ids: list[str],
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        include_inactive: bool = False,
    ) -> list[RetrievedChunk]:
        self.requested.append(list(entity_ids))
        return self._chunks[:top_k]


def _chunk(chunk_id: str, entity_ids: tuple[str, ...]) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=f"{chunk_id} 的正文",
        score=0.0,
        source=RecallSource.GRAPH,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id="doc-1",
            chunk_index=0,
            file_name="G540用户指南.pdf",
            entity_ids=entity_ids,
        ),
    )


def test_retrieve_scores_by_path_confidence_and_attaches_paths() -> None:
    """命中切片的分数取路径置信度，并附带关系链。"""
    path = GraphPath(
        nodes=("Product:g540", "Fault:g540:e4"),
        relations=("has_fault",),
        confidence=0.9,
    )
    graph = _FakeGraphStore([path])
    vectors = _FakeVectorStore(
        [
            _chunk("c1", ("Fault:g540:e4",)),
            _chunk("c2", ("Component:内存条",)),
        ]
    )
    retriever = GraphRetriever(
        graph,  # type: ignore[arg-type]
        vectors,  # type: ignore[arg-type]
        EntityLinker(graph),  # type: ignore[arg-type]
    )

    results = retriever.retrieve("G540 报 E4", 5)

    assert [chunk.chunk_id for chunk in results] == ["c1"]
    assert results[0].score == 0.9
    assert results[0].source is RecallSource.GRAPH
    assert results[0].graph_paths == (path,)
    assert results[0].rank == 1


def test_empty_link_returns_empty_without_querying() -> None:
    """问题里没有可识别实体时属于正常无命中，不应发起空查询。"""
    graph = _FakeGraphStore([])
    vectors = _FakeVectorStore([])
    retriever = GraphRetriever(
        graph,  # type: ignore[arg-type]
        vectors,  # type: ignore[arg-type]
        EntityLinker(graph),  # type: ignore[arg-type]
    )

    assert retriever.retrieve("怎么安装", 5) == []
    assert graph.queries == []


def test_storage_failure_is_reported() -> None:
    """图数据库故障必须显式抛出，由注册表降级其它路而不是伪装成无命中。"""
    graph = _FakeGraphStore([], fail=True)
    retriever = GraphRetriever(
        graph,  # type: ignore[arg-type]
        _FakeVectorStore([]),  # type: ignore[arg-type]
        EntityLinker(graph),  # type: ignore[arg-type]
    )

    try:
        retriever.retrieve("G540 报 E4", 5)
    except RetrievalError as error:
        assert "图谱多跳查询失败" in str(error)
    else:  # pragma: no cover - 断言失败路径
        raise AssertionError("预期抛出 RetrievalError")
