"""Milvus 存储层的集成测试。

覆盖重点：
- schema 能正常建起来，写入后 flush 即可检索。
- 文档级字段（product_models）的标量过滤生效。
- 软删除后默认检索不再命中，恢复后重新可见。
- 先删后写的重建语义不产生重复数据。

这些检查依赖真实 Milvus，因此标记为 integration；`make test` 不跑，
需要显式执行 `uv run pytest tests/integration -m integration`。
"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from shopkeeper_brain.config.constants import EMBEDDING_DIM
from shopkeeper_brain.core.chunk import Chunk, ChunkMetadata
from shopkeeper_brain.core.document import DocumentMetadata
from shopkeeper_brain.exceptions import StorageError
from shopkeeper_brain.storage.base import ChunkRecord
from shopkeeper_brain.storage.milvus_store import MilvusVectorStore

pytestmark = pytest.mark.integration

DIM = EMBEDDING_DIM


def _document(doc_id: str, models: tuple[str, ...]) -> DocumentMetadata:
    """构造测试文档元数据。"""
    now = datetime.now(UTC)
    return DocumentMetadata(
        doc_id=doc_id,
        file_hash=f"hash-{doc_id}",
        content_hash=f"content-{doc_id}",
        file_names=(f"{doc_id}.pdf",),
        product_models=models,
        brand="华为",
        product_line="擎云",
        category="pc",
        created_at=now,
        updated_at=now,
        ingested_at=now,
    )


def _record(
    document: DocumentMetadata,
    index: int,
    text: str,
) -> ChunkRecord:
    """构造测试切片记录。"""
    return ChunkRecord(
        chunk=Chunk(
            text=text,
            metadata=ChunkMetadata(
                chunk_id=f"{document.doc_id}_c{index:04d}",
                doc_id=document.doc_id,
                chunk_index=index,
                file_name=document.primary_file_name,
                page_no=index + 1,
                heading_path="第3章 > 内存",
                char_count=len(text),
                created_at=datetime.now(UTC),
            ),
        ),
        document=document,
        dense_vector=tuple([0.01] * DIM),
    )


@pytest.fixture
def store() -> MilvusVectorStore:
    """创建临时 collection，测试结束后删除。"""
    collection = f"shopkeeper_brain_test_{uuid4().hex[:8]}"
    instance = MilvusVectorStore(
        uri="http://localhost:19530",
        collection_name=collection,
        dimension=DIM,
    )
    try:
        instance.ensure_collection(recreate=True)
        yield instance
    finally:
        instance.drop_collection()


def test_upsert_search_and_filter(store: MilvusVectorStore) -> None:
    """写入、检索与 product_models 过滤。"""
    g540 = _document("doc-g540", ("G540",))
    s520 = _document("doc-s520", ("S520 Gen2",))
    store.upsert(
        [
            _record(g540, 0, "加装内存条前请断开电源。"),
            _record(g540, 1, "松开底盖螺丝后插入内存条。"),
            _record(s520, 0, "S520 Gen2 的内存安装方式相同。"),
        ]
    )
    store.flush()

    assert store.count_chunks() == 3
    hits = store.search_dense(tuple([0.01] * DIM), 5, tenant_id="default")
    assert len(hits) == 3
    assert all(hit.source.value == "dense" for hit in hits)

    filtered = store.search_dense(
        tuple([0.01] * DIM),
        5,
        tenant_id="default",
        expr='ARRAY_CONTAINS(product_models, "G540")',
    )
    assert len(filtered) == 2
    assert all(hit.metadata.doc_id == "doc-g540" for hit in filtered)


def test_soft_delete_hides_and_restores(store: MilvusVectorStore) -> None:
    """软删除只改标记，不改数据；检索默认过滤。"""
    document = _document("doc-soft", ("G540",))
    store.upsert([_record(document, 0, "待软删除的切片。")])
    store.flush()

    store.set_document_active(document.doc_id, active=False)
    assert store.count_chunks("is_active == true") == 0
    assert store.search_dense(tuple([0.01] * DIM), 5, tenant_id="default") == []
    # include_inactive=True 时仍能看到历史数据，证明是软删除而非物理删除。
    assert store.count_chunks() == 1

    store.set_document_active(document.doc_id, active=True)
    assert store.count_chunks("is_active == true") == 1


def test_reindex_is_idempotent(store: MilvusVectorStore) -> None:
    """先删后写不会产生重复切片。"""
    document = _document("doc-idempotent", ("G540",))
    records = [_record(document, index, f"切片 {index}") for index in range(3)]

    store.delete_by_document(document.doc_id)
    store.upsert(records)
    store.flush()
    store.delete_by_document(document.doc_id)
    store.upsert(records)
    store.flush()

    assert store.count_chunks(f'doc_id == "{document.doc_id}"') == 3


def test_missing_collection_raises(store: MilvusVectorStore) -> None:
    """写入不存在的 collection 必须显式报错，不能静默丢数据。"""
    store.drop_collection()
    with pytest.raises(StorageError):
        store.upsert([_record(_document("doc-x", ("G540",)), 0, "内容")])
