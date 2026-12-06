"""线程泵与 SSE 适配器的行为测试。

覆盖两个不常走、但一旦出错就很难排查的路径：
1. 客户端中断后，生产者线程必须停止，不能继续跑模型；
2. 流开始后的业务异常必须转成 error 帧，而不是让连接悬空。
"""

import asyncio
import json
import threading
import time
from collections.abc import Iterator

from shopkeeper_brain.api.stream.adapter import iterate_in_thread, ui_message_stream
from shopkeeper_brain.exceptions import GenerationError
from shopkeeper_brain.generation.generator import AnswerTextDelta


def parse_frames(frames: list[str]) -> list[dict]:
    """解析 SSE 帧，忽略终止帧。"""
    return [
        json.loads(frame[len("data: ") :].strip())
        for frame in frames
        if frame.startswith("data: ") and "[DONE]" not in frame
    ]


def test_iterate_in_thread_stops_producer_after_close() -> None:
    """异步生成器关闭后，生产者线程应在下一次循环退出。"""
    produced: list[int] = []
    first_yielded = threading.Event()

    def slow_iterator() -> Iterator[str]:
        yield "first"
        first_yielded.set()
        for index in range(10_000):
            time.sleep(0.005)
            produced.append(index)
            yield str(index)

    async def scenario() -> None:
        generator = iterate_in_thread(slow_iterator())
        assert await generator.__anext__() == "first"
        first_yielded.wait(timeout=1)
        await generator.aclose()
        produced_at_close = len(produced)
        await asyncio.sleep(0.2)
        # 允许关闭瞬间已进入循环的一两次产出，但不允许继续增长。
        assert len(produced) <= produced_at_close + 2

    asyncio.run(scenario())


def test_ui_stream_emits_error_frame_after_business_error() -> None:
    """流开始后的业务异常必须转成 error 帧并以 finish 收尾。"""

    def failing_events() -> Iterator[AnswerTextDelta]:
        yield AnswerTextDelta("部分答案")
        raise GenerationError("LLM 流式调用失败")

    async def collect() -> list[str]:
        return [
            frame
            async for frame in ui_message_stream(
                failing_events(),
                trace_id="trace-1",
            )
        ]

    frames = parse_frames(asyncio.run(collect()))
    types = [frame["type"] for frame in frames]

    assert types[0] == "start"
    assert "text-delta" in types
    assert types.index("text-end") < types.index("error")
    assert "finish" in types
    error_frame = next(frame for frame in frames if frame["type"] == "error")
    assert "LLM 流式调用失败" in error_frame["errorText"]
