"""统一错误映射测试。

错误结构是前端唯一需要兼容的失败形态。这里分别验证：
- 业务异常映射到正确的状态码与错误码；
- 参数校验失败仍是统一结构；
- 程序缺陷返回 500 且不泄露堆栈。
"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from shopkeeper_brain.api.errors import ApiError, register_exception_handlers
from shopkeeper_brain.api.middleware import RequestLogMiddleware
from shopkeeper_brain.exceptions import ConfigError, StorageError


def build_app() -> FastAPI:
    """构造只含错误场景的最小应用。"""
    app = FastAPI()
    register_exception_handlers(app)
    app.add_middleware(RequestLogMiddleware)

    @app.get("/duplicate")
    def duplicate() -> dict:
        raise ApiError("DUPLICATE_DOCUMENT", "该文档已存在", 409)

    @app.get("/storage")
    def storage() -> dict:
        raise StorageError("Milvus 连接失败")

    @app.get("/config")
    def config() -> dict:
        raise ConfigError("开关组合非法")

    @app.get("/boom")
    def boom() -> dict:
        raise RuntimeError("secret internal detail")

    @app.get("/validate")
    def validate(limit: int) -> dict:
        return {"limit": limit}

    return app


def test_api_error_keeps_custom_code_and_status() -> None:
    """显式业务错误应保留自定义错误码。"""
    with TestClient(build_app(), raise_server_exceptions=False) as client:
        response = client.get("/duplicate")

    assert response.status_code == 409
    body = response.json()
    assert body["code"] == "DUPLICATE_DOCUMENT"
    assert body["trace_id"] == response.headers["x-trace-id"]


def test_storage_error_maps_to_503() -> None:
    """能力层异常由全局映射翻译，路由无需写 try/except。"""
    with TestClient(build_app(), raise_server_exceptions=False) as client:
        response = client.get("/storage")

    assert response.status_code == 503
    assert response.json()["code"] == "STORAGE_ERROR"


def test_config_error_maps_to_400() -> None:
    """配置错误是客户端可修复的，返回 400。"""
    with TestClient(build_app(), raise_server_exceptions=False) as client:
        response = client.get("/config")

    assert response.status_code == 400
    assert response.json()["code"] == "CONFIG_ERROR"


def test_validation_error_is_unified() -> None:
    """参数校验失败使用同一套外层字段。"""
    with TestClient(build_app(), raise_server_exceptions=False) as client:
        response = client.get("/validate", params={"limit": "abc"})

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "VALIDATION_ERROR"
    assert "limit" in body["message"]
    assert "trace_id" in body


def test_unexpected_error_hides_internal_message() -> None:
    """程序缺陷不能把堆栈或内部细节返回给客户端。"""
    with TestClient(build_app(), raise_server_exceptions=False) as client:
        response = client.get("/boom")

    assert response.status_code == 500
    body = response.json()
    assert body["code"] == "INTERNAL_ERROR"
    assert "secret internal detail" not in body["message"]
    assert body["trace_id"]
