"""Neo4j 图存储的单元测试。

不依赖真实数据库：用假驱动记录 Cypher 与参数，验证「分组、参数化、
去重、降级」这些容易写错但不会在真库测试里稳定复现的行为。

真实读写行为由 `tests/integration/test_neo4j_store.py` 覆盖，
需要 Docker 中的 Neo4j 才能运行。
"""

from __future__ import annotations

from typing import Any

import pytest

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.graph import Entity, Relation
from shopkeeper_brain.core.retrieval import GraphPathPreference
from shopkeeper_brain.exceptions import ConfigError
from shopkeeper_brain.storage.factory import get_graph_store, reset_graph_store_cache
from shopkeeper_brain.storage.neo4j_store import Neo4jGraphStore, _split_entity_id


class _FakeSession:
    """记录 run 调用并返回预置记录的会话。"""

    def __init__(self, driver: _FakeDriver) -> None:
        self._driver = driver

    def __enter__(self) -> _FakeSession:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def run(self, query: str, parameters: dict[str, Any]) -> list[Any]:
        self._driver.calls.append((query, parameters))
        if self._driver.results:
            return self._driver.results.pop(0)
        return []


class _FakeDriver:
    """假驱动：按预置顺序返回查询结果。"""

    def __init__(self, results: list[list[Any]] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.results: list[list[Any]] = list(results or [])
        self.closed = False

    def session(self, database: str) -> _FakeSession:
        return _FakeSession(self)

    def verify_connectivity(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def _store() -> Neo4jGraphStore:
    store = Neo4jGraphStore(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="secret",
    )
    # 跳过建约束的两条语句，让断言只关注被测方法本身。
    store._schema_ready = True
    return store


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_factory_returns_neo4j_store_when_enabled() -> None:
    """启用图谱且密码非空时，工厂必须返回真实实现。"""
    reset_graph_store_cache()
    store = get_graph_store(_settings(neo4j_enabled=True, neo4j_password="secret"))
    assert isinstance(store, Neo4jGraphStore)


def test_factory_rejects_empty_password() -> None:
    """空密码连接必然失败，应在装配阶段就报配置错误。"""
    reset_graph_store_cache()
    with pytest.raises(ConfigError, match="NEO4J_PASSWORD"):
        get_graph_store(_settings(neo4j_enabled=True, neo4j_password=""))


def test_split_entity_id_handles_model_scoped_fault() -> None:
    """故障码 ID 里有两个冒号，只能切第一个。"""
    assert _split_entity_id("Fault:g540:e4") == ("Fault", "g540:e4")
    assert _split_entity_id("Component:内存条") == ("Component", "内存条")


def test_upsert_entities_writes_properties() -> None:
    """实体属性必须原样进入参数，不能被字符串化或丢失。"""
    store = _store()
    driver = _FakeDriver()
    store._driver_instance = driver

    store.upsert_entities(
        [
            Entity(
                "Component:内存条",
                "Component",
                "内存条",
                properties={"mention": "内存条"},
            )
        ]
    )

    query, parameters = driver.calls[0]
    assert "MERGE (e:Entity" in query
    assert parameters["rows"][0]["properties"] == {"mention": "内存条"}


def test_upsert_relations_groups_by_type_and_merges_endpoints() -> None:
    """不同关系类型必须分开执行，因为关系类型不能参数化。"""
    store = _store()
    driver = _FakeDriver()
    store._driver_instance = driver

    store.upsert_relations(
        [
            Relation("Fault:g540:e4", "caused_by", "Cause:排水泵堵塞"),
            Relation("Product:g540", "has_fault", "Fault:g540:e4"),
        ]
    )

    queries = [query for query, _ in driver.calls]
    assert len(queries) == 2
    assert any("`caused_by`" in query for query in queries)
    assert any("`has_fault`" in query for query in queries)
    # 端点用 ID 前缀补建占位节点，避免悬空边。
    rows = driver.calls[0][1]["rows"]
    assert rows[0]["source_type"] == "Fault"
    assert rows[0]["source_name"] == "g540:e4"


def test_upsert_relations_skips_unknown_type() -> None:
    """未注册的关系类型只跳过，不能让同批合法关系一起失败。"""
    store = _store()
    driver = _FakeDriver()
    store._driver_instance = driver

    store.upsert_relations(
        [
            Relation("Fault:g540:e4", "invented_relation", "Cause:x"),
            Relation("Fault:g540:e4", "caused_by", "Cause:x"),
        ]
    )

    assert len(driver.calls) == 1
    assert "`caused_by`" in driver.calls[0][0]


def test_query_neighbors_returns_empty_without_touching_driver() -> None:
    """空实体列表是正常情况，不应发起查询。"""
    store = _store()
    driver = _FakeDriver()
    store._driver_instance = driver

    assert store.query_neighbors([]) == []
    assert driver.calls == []


def test_query_neighbors_rejects_invalid_hops() -> None:
    """跳数会被拼进 Cypher，必须做范围校验。"""
    store = _store()
    store._driver_instance = _FakeDriver()

    with pytest.raises(ConfigError, match="GRAPH_MAX_HOPS"):
        store.query_neighbors(["Fault:e4"], hops=0)
    with pytest.raises(ConfigError, match="GRAPH_MAX_HOPS"):
        store.query_neighbors(["Fault:e4"], hops=6)


def test_query_neighbors_deduplicates_identical_paths() -> None:
    """正反两路查询可能返回同一条路径，必须按节点序列去重。"""
    store = _store()
    driver = _FakeDriver(
        results=[
            [
                {
                    "nodes": ["Fault:g540:e4", "Cause:堵塞", "Solution:清理"],
                    "relation_types": ["caused_by", "solved_by"],
                    "confidence": 0.9,
                },
                {
                    "nodes": ["Fault:g540:e4", "Cause:堵塞", "Solution:清理"],
                    "relation_types": ["caused_by", "solved_by"],
                    "confidence": 0.9,
                },
            ]
        ]
    )
    store._driver_instance = driver

    paths = store.query_neighbors(["Fault:g540:e4"], hops=2)

    assert len(paths) == 1
    assert paths[0].confidence == pytest.approx(0.9)


def test_query_neighbors_keeps_true_relation_direction() -> None:
    """查询必须分正反两路展开，而不是用无向遍历。"""
    store = _store()
    driver = _FakeDriver()
    store._driver_instance = driver

    store.query_neighbors(["Fault:g540:e4"], hops=2)

    query = driver.calls[0][0]
    assert "UNION" in query
    # 正向分支：起点在左；反向分支：起点在右，路径仍然从头到尾顺着关系方向。
    assert "->(other:Entity)" in query
    assert "(other:Entity)-[*" in query


def test_path_scope_is_parameterized_before_truncation() -> None:
    """若先截断再过滤，同名部件在其他手册中的高分路径会挤走正确证据。"""
    store = _store()
    driver = _FakeDriver()
    store._driver_instance = driver
    scope = GraphPathPreference(doc_ids=('a"b', "second"))
    store.query_neighbors(["Component:接口"], hops=2, limit=2, preference=scope)
    query, parameters = driver.calls[0]
    assert parameters["doc_ids"] == list(scope.doc_ids)
    assert 'a"b' not in query
    assert query.index("head(rels).doc_id IN $doc_ids") < query.index("LIMIT $limit")
    assert "all(rel IN rels WHERE coalesce(rel.doc_id" in query


def test_list_entity_names_returns_id_name_pairs() -> None:
    """实体名称表必须按 (ID, 显示名) 返回，供查询期实体链接使用。"""
    store = _store()
    driver = _FakeDriver(results=[[{"entity_id": "Product:g540", "name": "G540"}]])
    store._driver_instance = driver

    assert store.list_entity_names() == [("Product:g540", "G540")]
    assert "MATCH (e:Entity)" in driver.calls[0][0]


def test_delete_by_document_deletes_relations_only() -> None:
    """按文档删除只清关系，实体保持共享。"""
    store = _store()
    driver = _FakeDriver()
    store._driver_instance = driver

    store.delete_by_document("doc-1")

    query, parameters = driver.calls[0]
    assert "DELETE r" in query
    assert "DELETE e" not in query
    assert parameters["doc_id"] == "doc-1"


def test_health_check_returns_false_on_error() -> None:
    """探活失败返回 False，而不是把异常抛给健康检查端点。"""

    class _BrokenDriver(_FakeDriver):
        def verify_connectivity(self) -> None:
            raise RuntimeError("connection refused")

    store = _store()
    store._driver_instance = _BrokenDriver()

    assert store.health_check() is False
