"""持久化抽取器的单元测试。

覆盖重点：按文档删除、写图顺序、去重与 doc_id 归属。
这些行为决定「重新索引一份文档会不会误删其它文档的图数据」，
用记录调用的替身即可验证，不需要真实 Neo4j。
"""

from __future__ import annotations

from typing import Any

from shopkeeper_brain.core.chunk import Chunk, ChunkMetadata
from shopkeeper_brain.core.graph import Entity, ExtractionResult, Relation
from shopkeeper_brain.knowledge_graph.base import BaseEntityExtractor
from shopkeeper_brain.knowledge_graph.persisting_extractor import (
    PersistingEntityExtractor,
)


class _FakeExtractor(BaseEntityExtractor):
    """返回固定结果的抽取器替身。"""

    def __init__(self, result: ExtractionResult) -> None:
        self._result = result

    def extract(self, chunk: Chunk) -> ExtractionResult:
        return self._result

    def extract_batch(self, chunks: list[Chunk]) -> list[ExtractionResult]:
        return [self._result for _ in chunks]


class _FakeGraphStore:
    """记录调用顺序的图存储替身。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.entities: list[Entity] = []
        self.relations: list[Relation] = []

    def delete_by_document(self, doc_id: str) -> None:
        self.calls.append(("delete", doc_id))

    def upsert_entities(self, entities: list[Entity]) -> None:
        self.calls.append(("entities", len(entities)))
        self.entities.extend(entities)

    def upsert_relations(self, relations: list[Relation]) -> None:
        self.calls.append(("relations", len(relations)))
        self.relations.extend(relations)


def _chunk(chunk_id: str, doc_id: str) -> Chunk:
    return Chunk(
        text="内存条安装说明。",
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id=doc_id,
            chunk_index=0,
        ),
    )


def _result() -> ExtractionResult:
    entity = Entity("Component:内存条", "Component", "内存条")
    relation = Relation("Product:g540", "has_component", "Component:内存条")
    return ExtractionResult(
        entities=(entity,),
        relations=(relation,),
        entity_ids=("Component:内存条",),
    )


def test_batch_deletes_before_upsert_and_adds_doc_id() -> None:
    """重建一份文档必须先删旧关系，再写入带归属的新关系。"""
    store = _FakeGraphStore()
    extractor = PersistingEntityExtractor(_FakeExtractor(_result()), store)  # type: ignore[arg-type]

    extractor.extract_batch([_chunk("c1", "doc-1"), _chunk("c2", "doc-1")])

    assert [name for name, _ in store.calls] == [
        "delete",
        "entities",
        "relations",
    ]
    assert store.calls[0] == ("delete", "doc-1")
    assert len(store.entities) == 1
    assert store.relations[0].properties["doc_id"] == "doc-1"


def test_batch_groups_by_document() -> None:
    """一批里出现多个文档时，每个文档各自删除与写入。"""
    store = _FakeGraphStore()
    extractor = PersistingEntityExtractor(_FakeExtractor(_result()), store)  # type: ignore[arg-type]

    extractor.extract_batch([_chunk("c1", "doc-1"), _chunk("c2", "doc-2")])

    deletes = [value for name, value in store.calls if name == "delete"]
    assert deletes == ["doc-1", "doc-2"]


def test_single_chunk_extract_does_not_delete() -> None:
    """单块抽取无法判断是否全量重建，不能删除整份文档的旧关系。"""
    store = _FakeGraphStore()
    extractor = PersistingEntityExtractor(_FakeExtractor(_result()), store)  # type: ignore[arg-type]

    extractor.extract(_chunk("c1", "doc-1"))

    assert all(name != "delete" for name, _ in store.calls)


def test_empty_result_still_clears_stale_relations() -> None:
    """新版本抽不到内容时，旧关系必须清掉，避免图谱与正文脱节。"""
    store = _FakeGraphStore()
    empty = ExtractionResult()
    extractor = PersistingEntityExtractor(_FakeExtractor(empty), store)  # type: ignore[arg-type]

    extractor.extract_batch([_chunk("c1", "doc-1")])

    assert store.calls == [("delete", "doc-1")]
