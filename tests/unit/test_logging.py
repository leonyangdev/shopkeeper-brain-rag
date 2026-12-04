"""日志配置的行为测试。

为什么要测日志本身：日志走的是标准库 logging 这条通路，一旦有人把
logger_factory 换回 structlog 的 PrintLogger，pytest 的 caplog 与
live log 就再也看不到业务日志 —— 而这种回归不会让任何用例失败，
只会让排查问题时失去现场。这组测试把这条通路钉住。
"""

import logging

from shopkeeper_brain.utils.logging import (
    configure_logging,
    get_logger,
    new_trace_id,
)


def test_structlog_event_reaches_stdlib_logging(caplog) -> None:
    """structlog 打的日志必须能被标准库 logging 捕获。"""
    configure_logging()
    with caplog.at_level(logging.INFO):
        get_logger("demo").info("索引完成", chunks=42)

    assert "索引完成" in caplog.text
    # 结构化字段要出现在最终文本里，否则结构化日志退化成普通字符串
    assert "chunks=42" in caplog.text


def test_trace_id_is_injected_into_every_log(caplog) -> None:
    """设置了 trace_id 后，同一上下文内的日志都要带上它。"""
    configure_logging()
    trace_id = new_trace_id()
    with caplog.at_level(logging.INFO):
        get_logger("demo").info("开始检索")

    assert f"trace_id={trace_id}" in caplog.text


def test_repeated_configure_does_not_duplicate_handlers(monkeypatch) -> None:
    """重复调用不能叠加 handler，否则同一条日志会被打印多次。

    测试里会反复 configure_logging（不同用例可能要不同级别），
    如果每次都往 root 上挂一个 handler，日志很快就会出现 N 份重复。
    """
    # 先隔离掉 pytest 自己挂在 root 上的 handler，只数我们自己的
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])

    configure_logging()
    configure_logging()
    configure_logging()

    ours = [h for h in root.handlers if getattr(h, "_shopkeeper_brain", False)]
    assert len(ours) == 1
