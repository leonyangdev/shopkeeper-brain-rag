"""问答路由（SSE 流式）。

职责：接收 AI SDK 的 UIMessage 请求，返回 UI Message Stream 协议帧。

在分层中的位置：api/ 路由层。检索与生成在 `RAGPipeline.stream_answer`
中完成，帧编码与线程泵在 `api/stream/`。

设计要点：
- **响应是 `text/event-stream`，不是普通 JSON**：因此错误无法再用
  HTTP 状态码表达。参数校验失败在流开始前返回统一 JSON 错误；
  流开始后的失败通过 `type: "error"` 帧告诉前端。
- **绝不能开启响应缓冲**：`Cache-Control: no-cache`、
  `X-Accel-Buffering: no` 是保证 token 逐段到达浏览器的必要条件。
  nginx 场景下还需要在反代配置里 `proxy_buffering off`。
"""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from shopkeeper_brain.api.deps import (
    ApiContainer,
    get_container,
    resolve_ablation,
    resolve_agentic,
)
from shopkeeper_brain.api.errors import ApiError
from shopkeeper_brain.api.schemas import ChatRequest, ErrorResponse
from shopkeeper_brain.api.stream.adapter import ui_message_stream
from shopkeeper_brain.core.ablation import config_fingerprint
from shopkeeper_brain.utils.logging import get_logger, get_trace_id

logger = get_logger(__name__)

router = APIRouter(prefix="/chat", tags=["问答"])

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # nginx 看到这个头会关闭自身缓冲；没有它，流式答案会被攒成整段才下发。
    "X-Accel-Buffering": "no",
    # AI SDK 的传输层用它确认响应是 UI Message Stream 协议。
    "x-vercel-ai-ui-message-stream": "v1",
}


@router.post(
    "",
    summary="流式问答",
    description=(
        "接收 AI SDK `useChat` 发送的 UIMessage 列表，返回 "
        "AI SDK UI Message Stream Protocol (SSE)。"
        "帧顺序：start → reasoning → data-retrieval-trace → text-start → "
        "text-delta* → text-end → data-answer → data-citations → finish → [DONE]。"
        "前端可从 `message.parts` 中读取 `data-citations` 渲染引用。"
    ),
    responses={
        200: {
            "description": "SSE 事件流",
            "content": {
                "text/event-stream": {
                    "schema": {"type": "string"},
                    "example": 'data: {"type":"start","messageId":"msg_x"}\n\n',
                }
            },
        },
        400: {"model": ErrorResponse, "description": "问题为空或开关非法"},
        503: {"model": ErrorResponse, "description": "依赖不可用"},
    },
)
def chat(
    payload: ChatRequest,
    container: ApiContainer = Depends(get_container),
) -> StreamingResponse:
    """执行流式问答。"""
    question = _extract_question(payload)
    if not question:
        raise ApiError(
            "EMPTY_QUESTION",
            "未找到用户问题。请传 `question` 或 messages 中最后一条 user 消息。",
            400,
        )

    ablation = resolve_ablation(container.settings, payload.ablation)
    agentic = resolve_agentic(container.settings, payload.agentic)
    pipeline = container.build_rag_pipeline(ablation, agentic=agentic)
    trace_id = get_trace_id()
    logger.info(
        "问答请求开始",
        question_length=len(question),
        config_fingerprint=config_fingerprint(ablation, agentic),
        trace_id=trace_id,
    )
    # 传入的是生成器对象，检索会在适配层的生产者线程中才真正执行，
    # 不会阻塞当前事件循环。
    events = pipeline.stream_answer(
        question,
        trace_id=trace_id,
        thread_id=payload.thread_id or "",
    )
    return StreamingResponse(
        ui_message_stream(events, trace_id=trace_id),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


def _extract_question(payload: ChatRequest) -> str:
    """从请求中提取最后一条用户问题。

    兼容 AI SDK 的 `parts` 格式与普通聊天接口的 `content` 格式。
    从后往前找：多轮对话里最后一条 user 消息才是当前问题。
    """
    if payload.question and payload.question.strip():
        return payload.question.strip()

    for message in reversed(payload.messages):
        if message.role != "user":
            continue
        if message.content and message.content.strip():
            return message.content.strip()
        if message.parts:
            texts = [
                str(part.get("text", ""))
                for part in message.parts
                if part.get("type") == "text" and part.get("text")
            ]
            joined = "\n".join(texts).strip()
            if joined:
                return joined
    return ""
