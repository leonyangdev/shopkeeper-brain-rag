"""知识图谱预留实现的单元测试。

覆盖重点：空对象必须真的「什么都不做」并且不抛异常。
阶段 1~4 所有调用点都走这两个空实现，一旦它们抛错，
整条流水线会在无关图谱的阶段就崩掉。
"""

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.chunk import Chunk, ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.graph import Entity, ExtractionResult, Relation
from shopkeeper_brain.knowledge_graph.augmenter import (
    Neo4jGraphAugmenter,
    NoopGraphAugmenter,
)
from shopkeeper_brain.knowledge_graph.factory import (
    build_graph_augmenter,
    get_entity_extractor,
)
from shopkeeper_brain.knowledge_graph.null_extractor import NullEntityExtractor
from shopkeeper_brain.storage.factory import get_graph_store
from shopkeeper_brain.storage.null_graph_store import NullGraphStore


def _make_settings(**overrides: object) -> Settings:
    """构造不读 `.env` 的配置实例，避免测试受本地环境影响。"""
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_graph_store_defaults_to_null_implementation() -> None:
    """未启用 Neo4j 时，工厂必须返回空实现。

    这是「业务代码零条件判断」的前提：调用方拿到的永远是 BaseGraphStore，
    具体是不是空实现由工厂决定。
    """
    store = get_graph_store(_make_settings())
    assert isinstance(store, NullGraphStore)


def test_post_retrieval_augmentation_requires_an_explicit_store() -> None:
    """路径已附原文时，工厂不能自行从环境取图存储并重复查询。"""
    passthrough = build_graph_augmenter(None, max_hops=2, max_paths=10)
    assert isinstance(passthrough, NoopGraphAugmenter)
    # 旧置信度策略仍可通过注入存储恢复后置扩图，构造本身无需连接数据库。
    legacy = build_graph_augmenter(NullGraphStore(), max_hops=2, max_paths=10)
    assert isinstance(legacy, Neo4jGraphAugmenter)


def test_null_graph_store_writes_are_noop() -> None:
    """写入空实现不应报错，也不应留下任何状态。"""
    store = NullGraphStore()
    store.upsert_entities([Entity("Fault:E4", "Fault", "E4")])
    store.upsert_relations([Relation("Fault:E4", "has_cause", "Component:pump")])
    store.delete_by_document("doc-1")
    # 无副作用即正确；这里通过查询仍为空来间接确认
    assert store.query_neighbors(["Fault:E4"]) == []


def test_null_graph_store_query_returns_empty_list() -> None:
    """查询恒返回空列表（而非 None），调用方无需做 None 判断。"""
    store = NullGraphStore()
    assert store.query_neighbors([]) == []
    assert store.query_neighbors(["anything"], hops=2, limit=10) == []


def test_null_graph_store_health_check_is_true() -> None:
    """未启用不等于故障，健康检查应返回 True。

    若返回 False，健康检查端点会持续报红，掩盖真正的服务异常。
    """
    assert NullGraphStore().health_check() is True


def test_entity_extractor_defaults_to_null_implementation() -> None:
    """未启用图谱时，抽取器必须是空实现。"""
    extractor = get_entity_extractor(_make_settings())
    assert isinstance(extractor, NullEntityExtractor)


def test_null_extractor_returns_empty_result() -> None:
    """单条抽取返回空结果对象，而不是 None。"""
    chunk = Chunk(
        text="E4 故障通常由排水泵堵塞引起。",
        metadata=ChunkMetadata(chunk_id="doc_c0000", doc_id="doc", chunk_index=0),
    )
    result = NullEntityExtractor().extract(chunk)
    assert isinstance(result, ExtractionResult)
    assert result.is_empty
    assert result.entity_ids == ()


def test_null_extractor_batch_result_length_matches_input() -> None:
    """批量抽取必须返回与输入等长的列表。

    长度不一致会让调用方按索引回写 entity_ids 时错位，
    把 A 切片的实体写到 B 切片上，且不会报错。
    """
    chunks = [
        Chunk(
            text=f"内容 {index}",
            metadata=ChunkMetadata(
                chunk_id=f"doc_c{index:04d}", doc_id="doc", chunk_index=index
            ),
        )
        for index in range(5)
    ]
    results = NullEntityExtractor().extract_batch(chunks)
    assert len(results) == len(chunks)
    assert all(result.is_empty for result in results)


def test_recall_source_graph_is_reserved_but_defined() -> None:
    """图谱召回来源在阶段 1 就已定义，供阶段 5 使用。

    提前定义的原因：召回来源会写进评测报告与前端展示，
    枚举值一旦发布就不好改。
    """
    assert RecallSource.GRAPH == "graph"
