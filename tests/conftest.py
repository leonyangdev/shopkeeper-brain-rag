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
