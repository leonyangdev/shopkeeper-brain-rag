"""pytest 共享配置与 fixture。"""

from collections.abc import Iterator

import pytest

from shopkeeper_brain.config.settings import reset_settings_cache


@pytest.fixture(autouse=True)
def _reset_settings() -> Iterator[None]:
    """每个测试前后清空配置缓存。

    配置是 lru_cache 单例。若测试里用 monkeypatch 改环境变量，
    不清缓存就会读到上一个测试留下的实例，导致测试互相污染且难以定位。
    """
    reset_settings_cache()
    yield
    reset_settings_cache()


@pytest.fixture(autouse=True)
def _isolate_graph_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """清除开发者 shell 里导出的图谱环境变量。

    环境变量优先级高于 `.env`。阶段 5 开发时本机常会导出
    `NEO4J_ENABLED=true`，若测试直接读取它，「默认关闭」的断言会失败，
    且不同开发者的机器得到不同结果。测试必须只依赖代码默认值与 `.env`。
    """
    for name in (
        "NEO4J_ENABLED",
        "NEO4J_URI",
        "NEO4J_USER",
        "NEO4J_PASSWORD",
        "NEO4J_DATABASE",
        "ENABLE_GRAPH_RECALL",
        "GRAPH_RECALL_WEIGHT",
        "GRAPH_MAX_HOPS",
        "GRAPH_ENTITY_TYPES",
        "GRAPH_EXTRACT_WINDOW_CHARS",
        "GRAPH_EXTRACT_MODEL",
        "GRAPH_EXTRACT_MAX_TOKENS",
        "GRAPH_EXTRACT_CONCURRENCY",
        "GRAPH_EXTRACT_CACHE_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
