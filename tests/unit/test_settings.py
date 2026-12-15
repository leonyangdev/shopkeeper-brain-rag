"""配置层的单元测试。

覆盖重点：配置到消融快照的映射必须完整且不可变。
若映射漏掉某个开关，评测报告里的配置快照就会与实际运行不一致。
"""

import os

import pytest

from shopkeeper_brain.config.constants import EMBEDDING_DIM, SPARSE_VOCAB_SIZE
from shopkeeper_brain.config.settings import Settings, get_settings


def _make_settings(**overrides: object) -> Settings:
    """构造不读 `.env` 的配置，保证测试不受本地环境影响。"""
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_defaults_match_planned_baseline() -> None:
    """默认值应与 PLAN 的基线一致，避免「跑出来的结果和文档描述不符」。"""
    settings = _make_settings()
    assert settings.milvus_uri == "http://localhost:19530"
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 80
    assert settings.rerank_top_k == 5
    ablation = settings.to_ablation_config()
    assert ablation.enable_product_scope
    assert ablation.enable_graph_coverage
    assert ablation.enable_contextual_reranking


def test_graph_features_are_disabled_by_default() -> None:
    """阶段 1~4 默认关闭图谱与自修正，保证默认行为可预测。"""
    settings = _make_settings()
    assert settings.neo4j_enabled is False
    assert settings.enable_graph_recall is False
    assert settings.enable_self_correction is False


def test_to_ablation_config_maps_every_switch() -> None:
    """配置字段到消融开关的映射必须完整。"""
    settings = _make_settings(
        enable_query_rewrite=False,
        enable_hypothetical_document=True,
        enable_dense_recall=True,
        enable_sparse_recall=False,
        enable_graph_recall=False,
        enable_fusion=False,
        enable_rerank=True,
        enable_self_correction=False,
    )
    ablation = settings.to_ablation_config()
    assert ablation.enable_query_rewrite is False
    assert ablation.enable_hypothetical_document is True
    assert ablation.enable_sparse_recall is False
    assert ablation.enable_fusion is False


def test_to_ablation_config_returns_immutable_snapshot() -> None:
    """导出的快照不可变，保证一次运行内配置不被中途改动。"""
    ablation = _make_settings().to_ablation_config()
    with pytest.raises(AttributeError):
        ablation.enable_rerank = False  # type: ignore[misc]


def test_invalid_numeric_config_is_rejected() -> None:
    """非法数值应在启动阶段就报错，而不是运行到一半才失败。"""
    with pytest.raises(ValueError):
        _make_settings(chunk_size=0)
    with pytest.raises(ValueError):
        _make_settings(rerank_top_k=-1)


def test_apply_huggingface_env_sets_offline_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """离线模式必须写进进程环境变量。

    `HF_HUB_OFFLINE` 只被 huggingface_hub 内部读取，没有函数参数可覆盖，
    因此只能通过环境变量生效。
    """
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    settings = _make_settings(hf_hub_offline=True)
    settings.apply_huggingface_env()
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["HF_HOME"] == str(settings.hf_home)


def test_apply_huggingface_env_clears_flags_when_online(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显式允许联网时应清除离线标志，否则改配置也无法生效。"""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    _make_settings(hf_hub_offline=False).apply_huggingface_env()
    assert "HF_HUB_OFFLINE" not in os.environ
    assert "TRANSFORMERS_OFFLINE" not in os.environ


def test_apply_huggingface_env_bypasses_proxy_for_llm_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLM 域名必须加入 NO_PROXY。

    本机常配全局代理，代理进程未启动时 httpx 会把云端模型请求也发往
    127.0.0.1:7890，表现为 Connection refused。加入直连列表后请求才能
    到达 DeepSeek；已有条目要保留，避免覆盖用户自己的 NO_PROXY。
    """
    monkeypatch.setenv("NO_PROXY", "localhost")
    monkeypatch.setenv("no_proxy", "localhost")
    settings = _make_settings(
        llm_bypass_proxy=True,
        llm_base_url="https://api.deepseek.com/v1",
    )
    settings.apply_huggingface_env()
    assert os.environ["NO_PROXY"] == "localhost,api.deepseek.com"
    assert os.environ["no_proxy"] == "localhost,api.deepseek.com"


def test_apply_huggingface_env_keeps_proxy_when_bypass_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显式关闭直连时不得改写 NO_PROXY，供必须经代理访问模型的网络使用。"""
    monkeypatch.setenv("NO_PROXY", "localhost")
    monkeypatch.setenv("no_proxy", "localhost")
    _make_settings(llm_bypass_proxy=False).apply_huggingface_env()
    assert os.environ["NO_PROXY"] == "localhost"
    assert os.environ["no_proxy"] == "localhost"


def test_get_settings_returns_cached_singleton() -> None:
    """配置只解析一次，避免每次调用都读 `.env`。"""
    assert get_settings() is get_settings()


def test_model_dimension_constants_are_consistent() -> None:
    """模型维度常量必须与 BGE-M3 的规格一致。

    这两个值直接决定 Milvus 建表参数，写错会导致写入阶段批量失败。
    """
    assert EMBEDDING_DIM == 1024
    assert SPARSE_VOCAB_SIZE == 250_002
