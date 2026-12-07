"""Milvus 按实体回查切片的单元测试。

不连接真实 Milvus：用假客户端检查过滤表达式与结果包装。
``ARRAY_CONTAINS`` 的 OR 组合如果少了括号，会把其它租户的数据带出来，
这类错误在真实库上不一定立刻暴露，必须在纯逻辑层锁住。
"""

from __future__ import annotations

from typing import Any

from shopkeeper_brain.config.constants import FIELD_CHUNK_ID, FIELD_DOC_ID, FIELD_TEXT
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.storage.milvus_store import FIELD_ENTITY_IDS, MilvusVectorStore


class _FakeClient:
    """记录 query 参数并返回预置行。"""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.kwargs: dict[str, Any] | None = None

    def query(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.kwargs = kwargs
        return self.rows


def _store(rows: list[dict[str, Any]]) -> tuple[MilvusVectorStore, _FakeClient]:
    """绕过构造函数，直接注入假客户端。

    构造函数会连接 Milvus；纯逻辑测试不应依赖外部服务。
    """
    store = object.__new__(MilvusVectorStore)
    store._collection = "test_collection"  # type: ignore[attr-defined]
    store._dimension = 1024  # type: ignore[attr-defined]
    store._search_ef = 512  # type: ignore[attr-defined]
    client = _FakeClient(rows)
    store._client = client  # type: ignore[attr-defined]
    return store, client


def test_filter_combines_entity_clauses_with_or_and_scope_with_and() -> None:
    """实体之间 OR，租户与软删除必须 AND，且 OR 子句整体加括号。"""
    rows = [
        {
            FIELD_CHUNK_ID: "c1",
            FIELD_DOC_ID: "doc-1",
            FIELD_TEXT: "E4 表示排水泵堵塞",
            FIELD_ENTITY_IDS: ["Fault:g540:e4"],
        }
    ]
    store, client = _store(rows)

    results = store.search_by_entity_ids(
        ["Product:g540", "Fault:g540:e4"],
        5,
        tenant_id="default",
    )

    assert client.kwargs is not None
    filter_expr = str(client.kwargs["filter"])
    assert (
        'ARRAY_CONTAINS(entity_ids, "Product:g540") or '
        'ARRAY_CONTAINS(entity_ids, "Fault:g540:e4")' in filter_expr
    )
    assert "tenant_id" in filter_expr
    assert "is_active == true" in filter_expr
    assert len(results) == 1
    assert results[0].source is RecallSource.GRAPH
    assert results[0].score == 0.0
    assert results[0].metadata.entity_ids == ("Fault:g540:e4",)


def test_empty_entity_ids_returns_without_querying() -> None:
    """空实体列表是正常情况，不应发起一次无意义的查询。"""
    store, client = _store([])

    assert store.search_by_entity_ids([], 5) == []
    assert client.kwargs is None
