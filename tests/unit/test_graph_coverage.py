"""检验图谱证据选择的边界。

职责：复现单段相关性高但多个步骤无法同时进入提示词的问题。
在分层中的位置：只测试编排层的候选选择，不依赖模型、索引和评测题库。
设计要点：用构造的接线和校准主题分别验证路径归属、文档约束与组预算，
让模型版本变化不会掩盖排序错误。
"""

from dataclasses import replace

import pytest

from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.evidence import EvidenceHop
from shopkeeper_brain.core.retrieval import GraphPath, RetrievedChunk
from shopkeeper_brain.pipeline.evidence import complete_context
from shopkeeper_brain.pipeline.graph_coverage import graph_coverage_order

_QUESTION = "接线和校准各有哪些步骤？"
_HOPS = (
    EvidenceHop("从哪里接线", ("接线",), ("has_feature",)),
    EvidenceHop("如何校准", ("校准",), ("has_feature",)),
)


def _chunk(
    key: str,
    text: str,
    label: str = "",
    *,
    grounded: bool = False,
    doc: str = "meter",
    group: tuple[str, ...] = (),
) -> RetrievedChunk:
    """只有模型找到原文的路径才附带支持分，模拟多路融合后的真实候选。"""
    nodes = ("Product:meter", label) if label else ("Product:meter",)
    return RetrievedChunk(
        key,
        text,
        0.3,
        RecallSource.SPARSE,
        ChunkMetadata(key, doc, 0, entity_ids=nodes),
        graph_paths=(GraphPath(nodes, ("has_feature",)),) if grounded else None,
        graph_support=0.85 if grounded else 0.0,
        evidence_group=group,
    )


_POWER = _chunk("power", "确认供电")
_WIRE = _chunk("wire", "接线", "Feature:接线", grounded=True)
_CALIBRATE = _chunk("calibrate", "校准", "Feature:校准", grounded=True)
_RESET = _chunk("reset", "校准后要复位", "Feature:校准复位")
_GAP = _chunk("gap", "外包装清单")


def test_multiple_explicit_graph_topics_can_rescue_complementary_evidence() -> None:
    """没有拆题规则时也能从明确提及的实体出发，但不能把向量命中改报为图命中。"""
    original = [_POWER, _GAP, _WIRE, _CALIBRATE, _RESET]
    ranked = graph_coverage_order(_QUESTION, (), original, limit=4)
    assert [item.chunk_id for item in ranked] == [
        "power",
        "wire",
        "calibrate",
        "reset",
        "gap",
    ]
    assert [item.rank for item in ranked] == [1, 2, 3, 4, 5]
    assert ranked[3] == replace(_RESET, rank=4)
    assert original[1] is _GAP


def test_expansion_uses_only_new_entities_with_text_of_same_kind_in_same_doc() -> None:
    """路径、正文、实体类型和手册必须一致。表格的两段共同消耗两个名额。"""
    header = _chunk("header", "步骤与动作")
    row = _chunk("row", "校准程序", "Feature:校准流程", group=("header", "row"))
    items = [
        _WIRE,
        _CALIBRATE,
        _chunk("another", "校准检查", "Feature:校准检查", doc="another"),
        _chunk("product", "校准指引"),
        _chunk("wrong_type", "校准时有噪声", "Fault:校准噪声"),
        _chunk("no_text", "目录", "Feature:校准说明"),
        _chunk("same", "校准", "Feature:校准"),
        row,
        header,
    ]
    ranked = graph_coverage_order(
        _QUESTION, _HOPS, items, limit=4, hop_evidence=(_WIRE, _CALIBRATE)
    )
    assert [item.chunk_id for item in ranked[:4]] == [
        "wire",
        "calibrate",
        "header",
        "row",
    ]
    short = graph_coverage_order(_QUESTION, _HOPS, items, limit=3)
    assert not {"header", "row"} & {
        item.chunk_id for item in complete_context(short, 3)
    }


@pytest.mark.parametrize(
    "unreliable",
    [
        replace(_WIRE, graph_support=0.0),
        replace(_WIRE, graph_paths=None),
        replace(_WIRE, text="查看目录"),
        replace(_WIRE, metadata=replace(_WIRE.metadata, entity_ids=("Product:meter",))),
        _chunk("product", "接线", grounded=True),
    ],
)
def test_one_reliable_topic_never_displaces_the_semantic_order(
    unreliable: RetrievedChunk,
) -> None:
    """产品共现、没有原文的路径和跨段挂载均不足以触发多主题扩展。"""
    original = [_GAP, _POWER, unreliable, _CALIBRATE, _RESET]
    assert graph_coverage_order(_QUESTION, _HOPS, original, limit=4) == original


def test_nested_entity_names_and_single_slot_keep_original_order() -> None:
    """一个实体的简称不构成第二个需求，只有一个空位时也无法覆盖两跳。"""
    port = _chunk("port", "接线端口", "Feature:接线端口", grounded=True)
    original = [_GAP, _POWER, _WIRE, port, _CALIBRATE]
    assert graph_coverage_order("接线端口在哪", (), original, limit=3) == original
    assert graph_coverage_order(_QUESTION, _HOPS, original, limit=1) == original


def test_graph_expansion_does_not_override_a_more_specific_hop_winner() -> None:
    """局部精排胜出的向量段落不能被命中通用词的低分图段落挤掉。"""
    specific = _chunk("specific", "校准时先切换至自动模式")
    original = [_WIRE, specific, _POWER, _CALIBRATE, _RESET]
    assert (
        graph_coverage_order(
            _QUESTION, _HOPS, original, limit=3, hop_evidence=(_WIRE, specific)
        )
        == original
    )
