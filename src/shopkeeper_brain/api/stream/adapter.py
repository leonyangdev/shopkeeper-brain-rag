"""内部事件流到 AI SDK 协议帧的适配。

职责：消费 `RAGPipeline.stream_answer` 的同步事件流，翻译成 UI Message
Stream 的帧序列，并把阻塞的检索/生成放到独立线程执行。

在分层中的位置：api/stream/ 的适配层。协议细节由 `protocol.py` 负责，
本模块负责「顺序」与「并发」。

设计要点：
- **为什么需要线程泵**：BGE-M3 编码、Milvus 查询、litellm 流式读取都是
  同步阻塞调用。直接在 async 生成器里 for 循环会卡住事件循环，其他请求
  全部排队。用「生产者线程 + asyncio 队列」把阻塞逻辑隔离出去，事件循环
  只负责转发帧。
- **为什么不用 `asyncio.to_thread` 逐段取**：那会为每个 token 创建一次
  线程任务，开销远大于收益。一个常驻生产者线程持续把片段放入队列即可。
- **客户端断开时停止生产**：`useChat` 的停止按钮会 abort fetch，Starlette
  取消生成器。`finally` 里设置 stop 事件，生产者线程在下一次循环时退出，
  避免模型继续生成、白白消耗 token。
"""

import asyncio
import contextlib
import threading
import uuid
from collections.abc import AsyncIterator, Iterator

from shopkeeper_brain.api.errors import error_body
from shopkeeper_brain.api.serializers import answer_to_dict, state_to_trace
from shopkeeper_brain.api.stream.protocol import UIStreamWriter
from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.generation.generator import AnswerFinished, AnswerTextDelta
from shopkeeper_brain.pipeline.rag import RAGState, RAGStreamEvent, RetrievalCompleted
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 队列终止哨兵。不能复用 None：事件本身也可能是 None（当前不会，但别依赖）。
_DONE = object()


async def iterate_in_thread[T](iterator: Iterator[T]) -> AsyncIterator[T]:
    """在独立线程中消费同步迭代器，按原顺序异步产出。

    Args:
        iterator: 同步迭代器，允许阻塞。

    Yields:
        迭代器产出的每一项。

    Raises:
        迭代器内部抛出的异常会被重新抛出到异步调用方。
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[object] = asyncio.Queue()
    stopped = threading.Event()

    def enqueue(item: object) -> None:
        """从生产者线程安全地放入队列。事件循环关闭后静默丢弃。"""
        # 应用已关闭或事件循环已结束，此时没有消费者需要这份数据。
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(queue.put_nowait, item)

    def pump() -> None:
        try:
            for item in iterator:
                if stopped.is_set():
                    break
                enqueue(item)
        except BaseException as error:
            enqueue(error)
        else:
            enqueue(_DONE)

    thread = threading.Thread(target=pump, daemon=True, name="rag-stream-pump")
    thread.start()
    try:
        while True:
            item = await queue.get()
            if item is _DONE:
                break
            if isinstance(item, BaseException):
                raise item
            yield item  # type: ignore[misc]
    finally:
        stopped.set()


def _trace_summary(state: RAGState) -> str:
    """生成一段人类可读的检索过程摘要。

    它只用于 Reasoning 组件展示。精确的分路明细通过
    `data-retrieval-trace` 部件单独发送，两者用途不同：摘要给人看，
    结构给组件用。
    """
    if not state.recall_results:
        return "未执行召回。"
    counts = "、".join(
        f"{source} {len(chunks)} 条" for source, chunks in state.recall_results.items()
    )
    return (
        f"检索完成：{counts}；送入生成 {len(state.contexts)} 条上下文。"
        f"（trace_id: {state.trace_id}）"
    )


async def ui_message_stream(
    events: Iterator[RAGStreamEvent],
    *,
    trace_id: str,
) -> AsyncIterator[str]:
    """把 RAG 事件流翻译成 AI SDK UI Message Stream 的 SSE 帧。

    帧顺序固定为：
    `start` → `reasoning-*` → `data-retrieval-trace` → `text-start`
    → `text-delta`* → `text-end` → `data-answer` → `data-citations`
    → `finish` → `[DONE]`

    Args:
        events: `RAGPipeline.stream_answer` 返回的同步事件流。
        trace_id: 请求追踪 ID，会写进各个数据部件。

    Yields:
        SSE 帧字符串。
    """
    writer = UIStreamWriter(message_id=f"msg_{uuid.uuid4().hex[:12]}")
    yield writer.start()
    text_started = False

    try:
        async for event in iterate_in_thread(events):
            if isinstance(event, RetrievalCompleted):
                state = event.state
                for frame in writer.reasoning(_trace_summary(state)):
                    yield frame
                yield writer.data("retrieval-trace", state_to_trace(state))
            elif isinstance(event, AnswerTextDelta):
                if not text_started:
                    yield writer.text_start()
                    text_started = True
                yield writer.text_delta(event.text)
            elif isinstance(event, AnswerFinished):
                if text_started:
                    yield writer.text_end()
                    text_started = False
                answer = answer_to_dict(event.answer)
                yield writer.data("answer", answer)
                yield writer.data(
                    "citations",
                    {
                        "citations": answer["citations"],
                        "status": answer["status"],
                        "is_refused": answer["is_refused"],
                        "trace_id": trace_id,
                    },
                )
                yield writer.finish()
    except ShopkeeperBrainError as error:
        logger.warning("流式问答业务异常", error=str(error), trace_id=trace_id)
        if text_started:
            yield writer.text_end()
        yield writer.error(str(error))
        yield writer.finish("error")
    except Exception:
        logger.exception("流式问答未处理异常", trace_id=trace_id)
        if text_started:
            yield writer.text_end()
        body = error_body("INTERNAL_ERROR", "服务器内部错误，请稍后重试")
        yield writer.error(body["message"])
        yield writer.finish("error")

    yield writer.done()
