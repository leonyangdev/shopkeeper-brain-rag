"""消融开关的单元测试。

覆盖重点：开关独立性、降级校验、命令行覆盖、配置指纹。
这些性质直接决定消融实验的结论是否可信 —— 如果开关之间互相影响，
指标差异就无法归因到某项技术。
"""

from dataclasses import fields

import pytest

from shopkeeper_brain.core.ablation import AblationConfig, config_fingerprint
from shopkeeper_brain.core.agentic import AgenticConfig
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.exceptions import ConfigError


def test_default_config_enables_all_current_stage_techniques() -> None:
    """默认配置应开启阶段 1~4 已有的全部技术，保证开箱即用效果最好。"""
    config = AblationConfig()
    assert config.enable_dense_recall
    assert config.enable_sparse_recall
    assert config.enable_fusion
    assert config.enable_rerank
    # 阶段 5/6 才有的能力默认关闭
    assert not config.enable_graph_recall
    assert not config.enable_self_correction


def test_enabled_recall_sources_follows_switches() -> None:
    """开启的召回来源必须与开关一一对应。"""
    config = AblationConfig(
        enable_dense_recall=True,
        enable_sparse_recall=False,
        enable_graph_recall=False,
    )
    assert config.enabled_recall_sources() == [RecallSource.DENSE]


def test_ensure_valid_rejects_all_recalls_disabled() -> None:
    """所有召回关闭属于配置错误，必须立即报错而不是静默返回空结果。

    静默返回空会被误判为「检索效果差」，排查成本极高。
    """
    config = AblationConfig(
        enable_dense_recall=False,
        enable_sparse_recall=False,
        enable_graph_recall=False,
    )
    with pytest.raises(ConfigError, match="所有召回来源均已关闭"):
        config.ensure_valid()


def test_ensure_valid_passes_with_single_recall() -> None:
    """只开一路召回是合法配置（消融实验的基线组就需要它）。"""
    AblationConfig(enable_dense_recall=True, enable_sparse_recall=False).ensure_valid()


def test_with_overrides_by_alias() -> None:
    """短名覆盖应正确映射到字段。"""
    config = AblationConfig().with_overrides(disable=("rerank",))
    assert config.enable_rerank is False
    # 其余开关不受影响 —— 单一变量原则的基础
    assert config.enable_fusion is True
    assert config.enable_dense_recall is True


def test_with_overrides_accepts_full_field_name() -> None:
    """同时接受完整字段名，避免使用者记错写法。"""
    config = AblationConfig().with_overrides(disable=("enable_rerank",))
    assert config.enable_rerank is False


def test_with_overrides_rejects_conflicting_switch() -> None:
    """同一开关被同时开启与关闭时，结果不确定，必须报错。"""
    with pytest.raises(ConfigError, match="同时被开启与关闭"):
        AblationConfig().with_overrides(enable=("rerank",), disable=("rerank",))


def test_with_overrides_rejects_unknown_alias() -> None:
    """未知开关名必须报错。

    否则拼错的开关会被静默忽略，实验配置与预期不符却毫无提示。
    """
    with pytest.raises(ConfigError, match="未知的消融开关"):
        AblationConfig().with_overrides(disable=("reanker",))


def test_fingerprint_is_stable_for_same_config() -> None:
    """相同配置必须得到相同指纹，否则评测报告无法据此比对。"""
    base = AblationConfig()
    agentic = AgenticConfig()
    assert config_fingerprint(base, agentic) == config_fingerprint(base, agentic)


def test_fingerprint_changes_when_any_switch_changes() -> None:
    """任一开关变化都必须改变指纹，否则无法区分两次实验的配置。"""
    base = AblationConfig()
    changed = base.with_overrides(disable=("rerank",))
    agentic = AgenticConfig()
    assert config_fingerprint(base, agentic) != config_fingerprint(changed, agentic)


@pytest.mark.parametrize(
    "alias", ["product_scope", "contextual_reranking", "graph_coverage"]
)
def test_ranking_overrides_are_independent(alias: str) -> None:
    """单项消融只应改变对应字段和指纹，关闭后须恢复旧基线。"""
    base = AblationConfig()
    enabled = base.with_overrides(enable=(alias,))
    assert enabled.as_dict() == {**base.as_dict(), f"enable_{alias}": True}
    agentic = AgenticConfig()
    assert config_fingerprint(base, agentic) != config_fingerprint(enabled, agentic)
    assert enabled.with_overrides(disable=(alias,)) == base


def test_fingerprint_changes_when_agentic_params_change() -> None:
    """自修正参数变化也必须改变指纹。

    max_retry 从 2 改成 1 时 Recall 可能一分不差，但成本与延迟会变；
    指纹若不覆盖参数，两份报告会被误判为「同一配置」。
    """
    base = AblationConfig()
    agentic = AgenticConfig()
    changed = agentic.with_overrides({"max_retry": "1"})
    assert config_fingerprint(base, agentic) != config_fingerprint(base, changed)


def test_agentic_overrides_reject_unknown_and_invalid() -> None:
    """未知参数名与非数值都必须报配置错误，不能静默忽略。"""
    with pytest.raises(ConfigError, match="未知的 Agentic 参数"):
        AgenticConfig().with_overrides({"max_retires": "1"})
    with pytest.raises(ConfigError, match="需要数值"):
        AgenticConfig().with_overrides({"max_retry": "两次"})
    with pytest.raises(ConfigError, match="必须位于"):
        AgenticConfig().with_overrides({"context_quality_threshold": "1.5"})


def test_fingerprint_length() -> None:
    """指纹取 8 位十六进制，足够区分且便于在报告里肉眼比对。"""
    assert len(config_fingerprint(AblationConfig(), AgenticConfig())) == 8


def test_as_dict_covers_every_switch() -> None:
    """快照必须覆盖全部开关。

    漏掉任何一项，报告都无法证明「关闭了哪项技术」。
    """
    snapshot = AblationConfig().as_dict()
    # 新增字段时，若忘记在短名注册表中登记，仅核对旧清单仍会通过。
    assert set(snapshot) == {field.name for field in fields(AblationConfig)}
    assert set(snapshot) == {
        "enable_query_rewrite",
        "enable_hypothetical_document",
        "enable_dense_recall",
        "enable_sparse_recall",
        "enable_graph_recall",
        "enable_fusion",
        "enable_rerank",
        "enable_self_correction",
        "enable_hop_aware_reranking",
        "enable_graph_score_fusion",
        "enable_dynamic_top_k",
        "enable_iterative_retrieval",
        "enable_evidence_completion",
        "enable_product_scope",
        "enable_contextual_reranking",
        "enable_graph_coverage",
    }


def test_config_is_immutable() -> None:
    """配置不可变，防止运行期间被意外改动导致报告与实际执行不一致。"""
    config = AblationConfig()
    with pytest.raises(AttributeError):
        config.enable_rerank = False  # type: ignore[misc]
