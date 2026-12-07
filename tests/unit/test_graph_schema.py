"""知识图谱 schema 的单元测试。

覆盖重点：ID 稳定性、关系方向白名单、证据闸门。这三项决定了写进
Neo4j 的数据是否可信 —— 它们出错不会抛异常，只会让图谱静默变脏，
因此必须在纯逻辑层用单测锁住。
"""

import pytest
from pydantic import ValidationError

from shopkeeper_brain.core.graph import Entity
from shopkeeper_brain.knowledge_graph.schema import (
    RELATION_SPECS,
    SCHEMA_VERSION,
    EntityType,
    LLMExtraction,
    RelationType,
    build_entity_id,
    build_extraction_result,
    is_fault_code,
    normalize_name,
    schema_description,
)


def _extraction(payload: dict[str, object]) -> LLMExtraction:
    """从字典构造 LLM 输出，便于在用例里只写关心的字段。"""
    return LLMExtraction.model_validate(payload)


def test_normalize_name_unifies_width_whitespace_and_case() -> None:
    """全角、多余空白与英文大小写必须归一到同一个 ID 片段。"""
    assert normalize_name("  Ｅ４  ") == "e4"
    assert normalize_name("S520   Gen2") == "s520 gen2"
    assert normalize_name("内存条") == "内存条"


def test_fault_code_detection() -> None:
    """故障码与自然语言故障描述必须区分开。"""
    assert is_fault_code("E4")
    assert is_fault_code("Err-1")
    assert is_fault_code("F.01")
    assert not is_fault_code("开机无显示")
    assert not is_fault_code("排水泵堵塞")


def test_fault_id_is_scoped_by_product_model() -> None:
    """故障码按型号作用域，避免不同型号的 E4 被合并成同一个节点。"""
    assert (
        build_entity_id(EntityType.FAULT, "E4", product_model="G540") == "Fault:g540:e4"
    )
    assert (
        build_entity_id(EntityType.FAULT, "e4", product_model="S520 Gen2")
        == "Fault:s520 gen2:e4"
    )


def test_textual_fault_shares_id_across_models() -> None:
    """文字型故障是通用描述，不因型号不同而分裂成多个节点。"""
    assert (
        build_entity_id(EntityType.FAULT, "开机无显示", product_model="G540")
        == "Fault:开机无显示"
    )


def test_non_fault_entity_ignores_product_model() -> None:
    """型号只作用于故障码，部件与产品自身的 ID 不受当前窗口型号影响。"""
    assert (
        build_entity_id(EntityType.COMPONENT, "内存条", product_model="G540")
        == "Component:内存条"
    )
    assert build_entity_id(EntityType.PRODUCT, "G540") == "Product:g540"


def test_empty_entity_name_raises() -> None:
    """空名称必须报错而不是生成无法命中的空 ID。"""
    with pytest.raises(ValueError):
        build_entity_id(EntityType.COMPONENT, "   ")


def test_relation_direction_is_enforced() -> None:
    """反向关系必须被 Pydantic 拒绝，而不是悄悄写进图里。"""
    with pytest.raises(ValidationError):
        _extraction(
            {
                "entities": [],
                "relations": [
                    {
                        "source": "内存条",
                        "source_type": "Component",
                        "relation": "has_component",
                        "target": "G540",
                        "target_type": "Product",
                        "evidence": "内存条属于 G540",
                    }
                ],
            }
        )


def test_all_relation_types_have_specs() -> None:
    """枚举里的每种关系都必须有端点约束，否则校验时会 KeyError。"""
    assert set(RELATION_SPECS) == set(RelationType)


def test_hallucinated_entity_is_dropped_by_evidence_gate() -> None:
    """mention 不在原文中的实体必须被丢弃。"""
    raw = _extraction(
        {
            "entities": [
                {"type": "Component", "name": "内存条", "mention": "内存条"},
                {"type": "Component", "name": "显卡", "mention": "显卡"},
            ],
            "relations": [],
        }
    )
    result = build_extraction_result(raw, window_text="G540 支持加装内存条。")

    assert [entity.entity_id for entity in result.entities] == ["Component:内存条"]


def test_hallucinated_relation_is_dropped_by_evidence_gate() -> None:
    """evidence 不在原文中的关系必须被丢弃，即使端点都真实存在。"""
    raw = _extraction(
        {
            "entities": [
                {"type": "Fault", "name": "E4", "mention": "E4"},
                {"type": "Cause", "name": "排水泵堵塞", "mention": "排水泵堵塞"},
            ],
            "relations": [
                {
                    "source": "E4",
                    "source_type": "Fault",
                    "relation": "caused_by",
                    "target": "排水泵堵塞",
                    "target_type": "Cause",
                    "evidence": "E4 由排水泵堵塞引起",
                },
                {
                    "source": "E4",
                    "source_type": "Fault",
                    "relation": "caused_by",
                    "target": "排水泵堵塞",
                    "target_type": "Cause",
                    "evidence": "E4 由主板烧毁引起",
                },
            ],
        }
    )
    result = build_extraction_result(
        raw,
        window_text="E4 表示排水泵堵塞。",
    )

    assert len(result.relations) == 0


def test_relation_referencing_dropped_entity_is_dropped() -> None:
    """端点实体被闸门丢弃后，关系不能留下悬空边。"""
    raw = _extraction(
        {
            "entities": [
                {"type": "Fault", "name": "E4", "mention": "E4"},
            ],
            "relations": [
                {
                    "source": "E4",
                    "source_type": "Fault",
                    "relation": "caused_by",
                    "target": "主板烧毁",
                    "target_type": "Cause",
                    "evidence": "E4 由主板烧毁引起",
                }
            ],
        }
    )
    # 关系证据在原文中，但尾实体「主板烧毁」没有出现在实体列表，
    # 也没有通过闸门，因此关系必须一并丢弃。
    result = build_extraction_result(raw, window_text="E4 由主板烧毁引起。")

    assert len(result.entities) == 1
    assert len(result.relations) == 0


def test_whitespace_and_case_insensitive_evidence_match() -> None:
    """LLM 复制原文时改动空白或大小写，不应被误判为幻觉。"""
    raw = _extraction(
        {
            "entities": [
                {"type": "Product", "name": "G540", "mention": "g 540"},
            ],
            "relations": [],
        }
    )
    result = build_extraction_result(raw, window_text="G540 是商用台式机。")

    assert len(result.entities) == 1


def test_anchor_entities_bypass_evidence_gate() -> None:
    """锚点来自元数据而非模型，允许不出现在窗口正文里。"""
    anchor = Entity(
        entity_id="Product:g540",
        entity_type="Product",
        name="G540",
        properties={"source": "metadata"},
    )
    raw = _extraction({"entities": [], "relations": []})

    result = build_extraction_result(
        raw,
        window_text="本节介绍拆装步骤。",
        anchor_entities=[anchor],
    )

    assert result.entity_ids == ("Product:g540",)


def test_duplicate_entities_are_merged() -> None:
    """同一 ID 的多次出现只保留一个节点，属性取并集。"""
    raw = _extraction(
        {
            "entities": [
                {"type": "Component", "name": "内存条", "mention": "内存条"},
                {"type": "Component", "name": "内存条", "mention": "内存"},
            ],
            "relations": [],
        }
    )
    result = build_extraction_result(raw, window_text="内存条即内存。")

    assert len(result.entities) == 1
    assert result.entity_ids == ("Component:内存条",)


def test_duplicate_relations_keep_higher_confidence() -> None:
    """同一三元组重复出现时只保留置信度更高的一条。"""
    raw = _extraction(
        {
            "entities": [
                {"type": "Fault", "name": "E4", "mention": "E4"},
                {"type": "Cause", "name": "排水泵堵塞", "mention": "排水泵堵塞"},
            ],
            "relations": [
                {
                    "source": "E4",
                    "source_type": "Fault",
                    "relation": "caused_by",
                    "target": "排水泵堵塞",
                    "target_type": "Cause",
                    "evidence": "E4 表示排水泵堵塞",
                    "confidence": 0.6,
                },
                {
                    "source": "E4",
                    "source_type": "Fault",
                    "relation": "caused_by",
                    "target": "排水泵堵塞",
                    "target_type": "Cause",
                    "evidence": "排水泵堵塞会触发 E4",
                    "confidence": 0.9,
                },
            ],
        }
    )
    result = build_extraction_result(
        raw,
        window_text="E4 表示排水泵堵塞，排水泵堵塞会触发 E4。",
    )

    assert len(result.relations) == 1
    assert result.relations[0].confidence == pytest.approx(0.9)


def test_schema_version_is_non_empty() -> None:
    """缓存 key 依赖 schema 版本，空值会让所有版本共用同一份缓存。"""
    assert SCHEMA_VERSION


def test_schema_description_lists_every_relation() -> None:
    """提示词说明必须覆盖全部关系，否则模型不会输出未列出的类型。"""
    description = schema_description()
    for relation in RelationType:
        assert relation.value in description


def test_feature_relation_passes_validation() -> None:
    """v2 新增：Product has_feature Feature 必须能通过校验与证据闸门。"""
    raw = _extraction(
        {
            "entities": [
                {"type": "Product", "name": "RS-12", "mention": "RS-12"},
                {
                    "type": "Feature",
                    "name": "非接触交流电压测量",
                    "mention": "非接触交流电压测量",
                },
            ],
            "relations": [
                {
                    "source": "RS-12",
                    "source_type": "Product",
                    "relation": "has_feature",
                    "target": "非接触交流电压测量",
                    "target_type": "Feature",
                    "evidence": "RS-12 支持非接触交流电压测量",
                }
            ],
        }
    )
    result = build_extraction_result(
        raw,
        window_text="RS-12 支持非接触交流电压测量。",
    )

    assert any(r.relation_type == "has_feature" for r in result.relations)
    assert "Feature:非接触交流电压测量" in result.entity_ids


def test_feature_relation_rejects_wrong_direction() -> None:
    """Feature 不能作为 has_feature 的头，方向错误必须被拒绝。"""
    with pytest.raises(ValidationError):
        _extraction(
            {
                "entities": [],
                "relations": [
                    {
                        "source": "非接触交流电压测量",
                        "source_type": "Feature",
                        "relation": "has_feature",
                        "target": "RS-12",
                        "target_type": "Product",
                        "evidence": "RS-12 支持非接触交流电压测量",
                    }
                ],
            }
        )
