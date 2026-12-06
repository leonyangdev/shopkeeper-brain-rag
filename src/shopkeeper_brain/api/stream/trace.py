"""检索调试的阶段事件流。

职责：把 `RAGPipeline.stream_trace` 产出的阶段事件翻译成 SSE 帧。

在分层中的位置：api/stream/ 的协议适配层，与 `adapter.py`（AI SDK UI 协议）
并列 —— 调试页不是聊天，不需要 UI Message Stream 的部件语义。

设计要点：
- **为什么不用 AI SDK 协议**：调试页要按阶段渲染节点与 chunk 列表，需要
  「阶段名 + 耗时 + 结构化 payload」这种显式契约；套 UI 协议只能靠 `data-*`
  部件名隐式表达，字段语义反而更难读。
- **每帧自描述**：`type` + `stage` 让前端可以无状态地消费，中途取消或异常
  都不需要补帧。
- **异常也要发帧**：流式响应一旦开始就不能再改 HTTP 状态码，只能把错误
  作为一帧推给前端，否则前端会一直等到超时。
"""

from collections.abc import AsyncIterator, Iterator
from time import perf_counter

from shopkeeper_brain.api.serializers import answer_to_dict, chunk_to_data
from shopkeeper_brain.api.stream.adapter import iterate_in_thread
from shopkeeper_brain.api.stream.protocol import DONE_FRAME, encode_frame
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.generation.generator import AnswerFinished, AnswerTextDelta
from shopkeeper_brain.pipeline.rag import (
    ContextsBuilt,
    FusionCompleted,
    GraphAugmented,
    QueryUnderstood,
    RecallCompleted,
    RerankCompleted,
    RetrievalCompleted,
    RetrievalTraceEvent,
)
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

TraceEvent = RetrievalTraceEvent | AnswerTextDelta | AnswerFinished


def _chunks(chunks: tuple[RetrievedChunk, ...]) -> list[dict]:
    """把召回结果转成前端可直接渲染的结构。"""
    return [chunk_to_data(chunk).model_dump() for chunk in chunks]


def _stage_frame(event: TraceEvent) -> str:
    """把单个阶段事件编码成一帧。"""
    if isinstance(event, QueryUnderstood):
        return encode_frame(
            {
                "type": "stage",
                "stage": "query",
                "elapsed_ms": event.elapsed_ms,
                "payload": {
                    "question": event.question,
                    "retrieval_query": event.retrieval_query,
                    "applied_rewrite": event.applied_rewrite,
                    "applied_hyde": event.applied_hyde,
                },
            }
        )
    if isinstance(event, RecallCompleted):
        return encode_frame(
            {
                "type": "stage",
                "stage": "recall",
                "elapsed_ms": event.elapsed_ms,
                "payload": {
                    "source": str(event.source),
                    "chunks": _chunks(event.chunks),
                },
            }
        )
    if isinstance(event, FusionCompleted):
        return encode_frame(
            {
                "type": "stage",
                "stage": "fusion",
                "elapsed_ms": event.elapsed_ms,
                "payload": {"method": event.method, "chunks": _chunks(event.chunks)},
            }
        )
    if isinstance(event, RerankCompleted):
        return encode_frame(
            {
                "type": "stage",
                "stage": "rerank",
                "elapsed_ms": event.elapsed_ms,
                "payload": {
                    "applied": event.applied,
                    "candidates": event.candidates,
                    "chunks": _chunks(event.chunks),
                },
            }
        )
    if isinstance(event, ContextsBuilt):
        return encode_frame(
            {
                "type": "stage",
                "stage": "context",
                "elapsed_ms": event.elapsed_ms,
                "payload": {"chunks": _chunks(event.chunks)},
            }
        )
    if isinstance(event, GraphAugmented):
        return encode_frame(
            {
                "type": "stage",
                "stage": "graph",
                "elapsed_ms": event.elapsed_ms,
                "payload": {"paths": [path.as_readable() for path in event.paths]},
            }
        )
    if isinstance(event, AnswerTextDelta):
        return encode_frame({"type": "answer-delta", "text": event.text})
    if isinstance(event, AnswerFinished):
        return encode_frame({"type": "answer", **answer_to_dict(event.answer)})
    raise TypeError(f"未知的事件类型：{type(event)!r}")


async def retrieval_trace_stream(
    events: Iterator[TraceEvent],
    *,
    trace_id: str,
    ablation: dict[str, bool],
    config_fingerprint: str,
) -> AsyncIterator[str]:
    """把阶段事件流翻译成 SSE 帧。

    Args:
        events: `RAGPipeline.stream_trace` 返回的同步事件流。
        trace_id: 请求追踪 ID。
        ablation: 本次运行的开关快照，前端据此决定画哪些节点。
        config_fingerprint: 开关指纹，前端展示在画布角落便于对照实验。

    Yields:
        `start` → 若干 `stage` / `answer-delta` / `answer` → `done` 或
        `error` → `[DONE]`。
    """
    started = perf_counter()
    yield encode_frame(
        {
            "type": "start",
            "trace_id": trace_id,
            "ablation": ablation,
            "config_fingerprint": config_fingerprint,
        }
    )
    try:
        async for event in iterate_in_thread(events):
            if isinstance(event, RetrievalCompleted):
                yield encode_frame(
                    {
                        "type": "done",
                        "trace_id": event.state.trace_id,
                        "question": event.state.question,
                        "retrieval_query": event.state.retrieval_query,
                        "ranked_chunk_ids": list(event.state.ranked_chunk_ids),
                        "context_count": len(event.state.contexts),
                        "elapsed_ms": round((perf_counter() - started) * 1000, 1),
                    }
                )
            else:
                yield _stage_frame(event)
    except Exception as error:
        # 流式响应已经开始，HTTP 状态码改不了；把错误作为一帧推给前端，
        # 否则调试页会一直等到超时都不知道发生了什么。
        logger.warning(
            "检索调试流式失败",
            error=str(error),
            trace_id=trace_id,
        )
        yield encode_frame({"type": "error", "message": str(error)})
    yield DONE_FRAME
