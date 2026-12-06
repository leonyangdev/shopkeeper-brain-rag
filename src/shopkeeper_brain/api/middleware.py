"""请求日志与追踪中间件。

职责：为每个 HTTP 请求建立 `trace_id`，写回响应头，并记录方法、路径、
状态码与耗时。

在分层中的位置：api/ 的横切模块。

设计要点：
- **用纯 ASGI 中间件而不是 `BaseHTTPMiddleware`**：后者会把响应包进一层
  anyio 内存流，在 SSE 场景下更容易出现缓冲或取消传播不一致的问题。
  纯 ASGI 实现只包 `send`，对流式响应完全透明。
- **优先沿用上游追踪 ID**：网关或前端已经生成 ID 时继续使用，
  跨服务调用链才能拼接完整；没有时才新生成。
- **响应头 `X-Trace-Id` 必须暴露给浏览器**：CORS 默认只让前端读取
  简单响应头，追踪 ID 需要在 `expose_headers` 里显式放行。
"""

import time
from collections.abc import Awaitable, Callable
from typing import Any

from starlette.datastructures import Headers, MutableHeaders

from shopkeeper_brain.utils.logging import (
    get_logger,
    new_trace_id,
    set_trace_id,
)

logger = get_logger(__name__)

Message = dict[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]


class RequestLogMiddleware:
    """记录每个请求的耗时与状态，并注入 trace_id。"""

    def __init__(self, app: Any) -> None:
        self._app = app

    async def __call__(self, scope: Message, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        trace_id = (
            headers.get("x-trace-id") or headers.get("x-request-id") or new_trace_id()
        )
        set_trace_id(trace_id)
        started = time.perf_counter()
        status_code = 0

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                response_headers = MutableHeaders(scope=message)
                response_headers["X-Trace-Id"] = trace_id
            await send(message)

        method = scope.get("method", "")
        path = scope.get("path", "")
        try:
            await self._app(scope, receive, send_wrapper)
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "HTTP 请求完成",
                method=method,
                path=path,
                status_code=status_code,
                elapsed_ms=round(elapsed_ms, 1),
                trace_id=trace_id,
            )
