"""型号目录的匹配与过滤测试。

职责：检验合并手册、系列名和相似型号，防止错误地收窄检索范围。
在分层中的位置：领域逻辑与 Milvus 适配器的边界。
设计要点：模拟目录查询，直接检查租户和软删除约束是否进入存储表达式。
"""

import json
from unittest.mock import Mock

import pytest

from shopkeeper_brain.core.product_scope import matching_product_ids
from shopkeeper_brain.exceptions import StorageError
from shopkeeper_brain.storage.milvus_store import MilvusVectorStore


@pytest.mark.parametrize(
    ("question", "model"),
    [
        ("ｂ３－２４１Ｈ 的视频接口", "B3-241H"),
        ("b3 241H 支持投屏吗", "B3-241H"),
        ("HAK 180 的说明书", "hak180"),
        ("MateStation S 支持什么设备", "MateStation S"),
        ("ZX 20 系列能存几组参数", "ZX20ABC"),
        ("ZX20B 接口有哪些", "ZX20ABC"),
    ],
)
def test_aliases_can_match_without_a_graph_node(question: str, model: str) -> None:
    """旧文档缺少图节点时，可信的型号目录仍然能服务向量路。"""
    assert matching_product_ids(question, (model,), (), "") == ()


@pytest.mark.parametrize(
    ("question", "model"),
    [
        ("L420x", "L420"),
        ("L420-X", "L420"),
        ("L420 X", "L420"),
        ("L420", "L420x"),
        ("PL420", "L420"),
        ("L420+", "L420"),
        ("ZX20", "ZX20ABC"),
        ("ZX20D", "ZX20ABC"),
        ("ZX20A", "ZX20+"),
        ("ZX20A+", "ZX20+"),
        ("ZX20X", "ZX20XE"),
        ("ZX 20 Gen3", "ZX20 Gen2"),
        ("Windows 11 用哪个驱动", "Windows11"),
        ("USB 3.0 兼容吗", "USB3.0"),
    ],
)
def test_partial_codes_do_not_restrict_search(question: str, model: str) -> None:
    """型号有后缀时必须核对完整边界，防止子串命中使正确手册失去参选机会。"""
    assert matching_product_ids(question, (model,), (), "") is None


def test_old_documents_can_recover_their_model_from_the_cover_or_name() -> None:
    """缺少元数据时只把可信的型号视为锚点，排除同页的操作系统实体。"""
    names = ("Product:rs-12", "Product:windows11_02", "Feature:蓝牙")
    assert matching_product_ids("RS12", (), names, "说明书.pdf") == ("Product:rs-12",)
    assert matching_product_ids("RS12", (), (), "RS-12使用手册.pdf") == ()
    assert matching_product_ids("Windows11", (), names, "说明书.pdf") is None
    assert matching_product_ids("RS12", ("RS10",), names, "RS12.pdf") is None


def test_series_scope_requires_declared_family_and_accepts_file_anchors() -> None:
    """合写的产品族能找到真实图节点，语种后缀不应成为用户必须输入的型号。"""
    assert matching_product_ids("ZX 20 C+", ("ZX20+",), (), "ZX20+系列.pdf") == ()
    anchors = ("Product:zx20abc-cn-guide",)
    assert matching_product_ids("ZX20B", ("ZX20ABC",), anchors, "") == anchors


def test_shared_document_anchors_and_filter_preserve_visibility() -> None:
    """同一型号有两份手册时保留并集，主型号的图节点能服务合并后的别名。"""
    store = object.__new__(MilvusVectorStore)
    store._collection = "manuals"
    client = Mock()
    store._client = client
    client.query.return_value = [
        {
            "doc_id": "shared",
            "product_models": ["G540", "S520 Gen2"],
            "entity_ids": ["Product:g540", "Product:other", "Component:电源"],
        },
        {"doc_id": "safety", "product_models": ["S520 Gen2"]},
        {"doc_id": 'display"guide', "product_models": ["M272Q"]},
        {"doc_id": "other", "product_models": ["M272QX"]},
    ]
    scope = store.resolve_product_scope(
        "S520 Gen2 如何接 M272Q？", tenant_id="tenant-a"
    )
    assert scope is not None
    assert scope.doc_ids == ('display"guide', "safety", "shared")
    assert scope.product_ids == ("Product:g540",)
    assert scope.expr == f"doc_id in {json.dumps(scope.doc_ids)}"
    assert scope.combine(None) == scope.expr
    assert scope.combine("a or b") == f"({scope.expr}) and (a or b)"
    query = client.query.call_args.kwargs
    assert 'tenant_id == "tenant-a"' in query["filter"]
    assert "is_active == true" in query["filter"]
    assert "chunk_index == 0" in query["filter"]
    assert set(query["output_fields"]) == {
        "doc_id",
        "file_name",
        "product_models",
        "entity_ids",
    }


def test_unknown_product_and_storage_failure_are_distinct() -> None:
    """目录无命中与存储故障应区分，编排层才能记录真实的降级原因。"""
    store = object.__new__(MilvusVectorStore)
    store._collection = "manuals"
    client = Mock()
    store._client = client
    client.query.return_value = [{"doc_id": "guide", "product_models": ["ZX20"]}]
    assert store.resolve_product_scope(" ") is None
    client.query.assert_not_called()
    assert store.resolve_product_scope("ZX21") is None
    client.query.side_effect = RuntimeError("连接失败")
    with pytest.raises(StorageError, match="连接失败"):
        store.resolve_product_scope("ZX20")
