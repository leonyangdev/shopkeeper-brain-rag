"""结构化日志与请求追踪。

职责：统一日志格式，并让一个请求的日志可以靠 `trace_id` 串起来。

在分层中的位置：基础层 utils/。被所有层调用。

设计要点：
- 用 `structlog` 而非 `print` 或标准库 `logging`：结构化日志的字段是键值对，
  可以直接被日志系统按字段检索（「查所有 retrieval_ms > 500 的请求」），
  字符串日志做不到。
- `trace_id` 用 `ContextVar` 而不是函数参数逐层传递：如果靠参数传，
  每个函数签名都要多一个参数，污染全项目接口；`ContextVar` 在同一
  async 任务内自动隔离，无需任何传递代码。
- 开发环境输出带颜色的可读行，生产环境输出 JSON。
  可读行便于人看，JSON 便于机器聚合，两者用途不同不应混用。
"""

import logging
import sys
import uuid
from contextvars import ContextVar
from typing import Any

import structlog

# 当前请求的追踪 ID。默认空字符串表示「不在请求上下文中」（如脚本启动阶段）。
_trace_id: ContextVar[str] = ContextVar("trace_id", default="")


def new_trace_id() -> str:
    """生成并设置新的追踪 ID。

    用 uuid4 前 8 位而非完整 UUID：日志里够用，且肉眼比对时不容易看错。

    Returns:
        新的追踪 ID。
    """
    value = uuid.uuid4().hex[:8]
    _trace_id.set(value)
    return value


def get_trace_id() -> str:
    """读取当前追踪 ID。"""
    return _trace_id.get()


def set_trace_id(value: str) -> None:
    """显式设置追踪 ID。

    API 中间件用它在请求入口设置 ID，使同一次请求内的所有日志共享同一标识。
    若请求头已带追踪 ID（如网关透传），沿用它而不是新生成，
    这样跨服务调用链才能拼接完整。
    """
    _trace_id.set(value)


def _inject_trace_id(_logger: Any, _method: str, event_dict: dict) -> dict:
    """structlog 处理器：把当前 trace_id 注入每条日志。

    放在处理器里而不是调用 `get_logger` 时读一次，是因为 trace_id 会在
    请求生命周期内变化，而 logger 通常按模块名创建一次、长期复用。
    """
    if trace_id := _trace_id.get():
        event_dict["trace_id"] = trace_id
    return event_dict


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """初始化全局日志配置。

    应在应用启动时调用一次。重复调用会重新绑定配置，测试里可反复调用。

    Args:
        level: 日志级别名称，如 INFO / DEBUG。
        json_logs: True 输出 JSON 行（生产），False 输出可读行（开发）。
    """
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
    )

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        _inject_trace_id,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=False),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    renderer: Any = (
        structlog.processors.JSONRenderer(ensure_ascii=False)
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())
    )

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> Any:
    """获取结构化 logger。

    Args:
        name: 调用方模块名，便于定位日志来源。省略时用根 logger。

    Returns:
        structlog 的 BoundLogger。
    """
    return structlog.get_logger(name) if name else structlog.get_logger()
