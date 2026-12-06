"""统一错误响应与异常映射。

职责：把所有异常转换成 `{code, message, trace_id}` 三段式 JSON，
让前端只需处理一种错误结构。

在分层中的位置：api/ 的横切模块，被应用工厂注册为全局异常处理器。

设计要点：
- **业务异常与程序缺陷必须区分**：`ShopkeeperBrainError` 子类是可预期错误
  （配置错、Milvus 连不上、LLM 超时），返回 4xx/5xx 并带明确 code；
  其他异常说明代码有 bug，统一 500 且不把堆栈细节暴露给客户端。
- **`trace_id` 必须出现在错误体里**：用户报错时只需复制这个 ID，
  就能在日志中找回整条请求链路。没有它，前端只能看到「服务器错误」。
- **错误码用大写常量字符串而不是数字**：前端按 `code` 分支比按 HTTP
  状态码更精确 —— 同为 400，可能意味着文件格式错误，也可能意味着开关冲突。
"""

from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from shopkeeper_brain.exceptions import (
    ConfigError,
    ConversationError,
    EmbeddingError,
    EvaluationError,
    GenerationError,
    ParsingError,
    RerankError,
    RetrievalError,
    ShopkeeperBrainError,
    StorageError,
)
from shopkeeper_brain.utils.logging import get_logger, get_trace_id

logger = get_logger(__name__)

# 业务异常 → (HTTP 状态码, 错误码)。顺序无关：异常类之间没有继承关系，
# 每个分支都能精确命中。新增异常类型时在这里补一行即可。
_ERROR_MAPPING: dict[type[ShopkeeperBrainError], tuple[int, str]] = {
    ConfigError: (400, "CONFIG_ERROR"),
    EvaluationError: (400, "EVALUATION_ERROR"),
    ParsingError: (422, "PARSING_ERROR"),
    EmbeddingError: (503, "EMBEDDING_ERROR"),
    StorageError: (503, "STORAGE_ERROR"),
    ConversationError: (503, "CONVERSATION_STORE_UNAVAILABLE"),
    RetrievalError: (502, "RETRIEVAL_ERROR"),
    RerankError: (502, "RERANK_ERROR"),
    GenerationError: (502, "GENERATION_ERROR"),
}


class ApiError(Exception):
    """带 HTTP 语义的业务异常。

    用于「请求本身不合法」这类不属于能力层的错误，例如上传的不是 PDF、
    文档不存在。能力层异常不要包成它 —— 由全局映射统一翻译，
    避免每个路由重复写 try/except。
    """

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        """初始化。

        Args:
            code: 面向客户端的稳定错误码，如 `DUPLICATE_DOCUMENT`。
            message: 面向用户的中文说明。
            status_code: HTTP 状态码。
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def error_body(code: str, message: str) -> dict[str, str]:
    """构造统一错误体。"""
    return {
        "code": code,
        "message": message,
        "trace_id": get_trace_id(),
    }


def _json_error(
    status_code: int,
    code: str,
    message: str,
    *,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """返回统一结构的 JSON 错误响应。"""
    return JSONResponse(
        status_code=status_code,
        content=error_body(code, message),
        headers=dict(headers) if headers else None,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """把所有异常处理器注册到应用。

    之所以集中注册而不是在每个路由里 try/except：路由数量会随阶段增长，
    漏写一处就会出现「这个接口的错误结构和别的不一样」，前端无法统一处理。
    """

    @app.exception_handler(ApiError)
    async def _handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return _json_error(exc.status_code, exc.code, exc.message)

    @app.exception_handler(ShopkeeperBrainError)
    async def _handle_business_error(
        _request: Request,
        exc: ShopkeeperBrainError,
    ) -> JSONResponse:
        status_code, code = _ERROR_MAPPING.get(type(exc), (500, "BUSINESS_ERROR"))
        logger.warning(
            "业务异常",
            error_type=type(exc).__name__,
            error=str(exc),
            status_code=status_code,
        )
        return _json_error(status_code, code, str(exc))

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        # 只把前三条字段错误拼进消息，避免大请求体产生一屏无用细节。
        details = [
            f"{'.'.join(str(part) for part in error.get('loc', ()))}: {error.get('msg')}"
            for error in exc.errors()[:3]
        ]
        message = "请求参数校验失败：" + "；".join(details)
        return _json_error(422, "VALIDATION_ERROR", message)

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        code = {
            404: "NOT_FOUND",
            405: "METHOD_NOT_ALLOWED",
            413: "PAYLOAD_TOO_LARGE",
        }.get(exc.status_code, "HTTP_ERROR")
        return _json_error(
            exc.status_code,
            code,
            str(exc.detail),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        # 程序缺陷不能把堆栈返回给客户端，但必须完整写进日志。
        logger.exception("未处理异常", error_type=type(exc).__name__)
        return _json_error(500, "INTERNAL_ERROR", "服务器内部错误，请稍后重试")


def ok(data: Any, *, code: str = "OK", message: str = "success") -> dict[str, Any]:
    """构造成功响应体。

    与错误体共用同一套外层字段，前端只需要判断 `code == "OK"`。
    """
    return {
        "code": code,
        "message": message,
        "data": data,
        "trace_id": get_trace_id(),
    }
