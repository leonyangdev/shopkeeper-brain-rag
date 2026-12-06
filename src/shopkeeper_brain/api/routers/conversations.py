"""对话记录路由。

职责：对话会话与消息的增删改查，供前端侧边栏与对话页使用。

在分层中的位置：api/ 路由层，只依赖 `BaseConversationStore` 抽象
（通过容器取得），不 import PostgreSQL 实现。

设计要点：
- **全部用同步 `def`**：SQLAlchemy 的 Session 是阻塞 API。写成 `async def`
  会在事件循环里直接执行 SQL，一个慢查询就卡住所有请求；写成 `def`
  FastAPI 会把它丢进线程池，与 `chat.py` 用线程泵是同一个理由。
- **消息整份替换**：前端一轮对话结束后回写完整数组，接口天然幂等，
  重试不会产生重复消息。
- **标题由服务端生成**：放在前端会让「标题规则」散落在浏览器里，换端
  （移动端、命令行）就得重写一遍。
"""

from fastapi import APIRouter, Depends, Query

from shopkeeper_brain.api.deps import ApiContainer, get_container
from shopkeeper_brain.api.errors import ApiError, ok
from shopkeeper_brain.api.schemas import (
    ApiResponse,
    ConversationDetailData,
    ConversationItem,
    ConversationListData,
    ConversationMessage,
    CreateConversationData,
    ErrorResponse,
    ReplaceMessagesData,
    ReplaceMessagesRequest,
)
from shopkeeper_brain.conversation.base import (
    ConversationRecord,
    ConversationSummary,
    MessageRecord,
)
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/conversations", tags=["对话记录"])

# 与前端侧边栏的截断长度保持一致：标题只是索引，完整问题在消息里。
_TITLE_MAX_LENGTH = 24


@router.get(
    "",
    response_model=ApiResponse[ConversationListData],
    summary="对话列表",
    description="按最近更新倒序返回会话摘要（不含消息正文），最多 `limit` 条。",
    responses={503: {"model": ErrorResponse, "description": "对话数据库不可用"}},
)
def list_conversations(
    limit: int = Query(default=100, ge=1, le=500),
    container: ApiContainer = Depends(get_container),
) -> dict:
    """列出对话。"""
    summaries = container.conversation_store.list_conversations(limit=limit)
    return ok(
        ConversationListData(
            items=[_to_item(summary) for summary in summaries]
        ).model_dump()
    )


@router.post(
    "",
    response_model=ApiResponse[CreateConversationData],
    summary="新建对话",
    description="创建一个空会话，返回其 ID。前端点「新对话」时调用。",
    responses={503: {"model": ErrorResponse, "description": "对话数据库不可用"}},
)
def create_conversation(
    container: ApiContainer = Depends(get_container),
) -> dict:
    """新建空会话。"""
    record = container.conversation_store.create_conversation()
    logger.info("新建对话", conversation_id=record.id)
    return ok(CreateConversationData(conversation_id=record.id).model_dump())


@router.get(
    "/{conversation_id}",
    response_model=ApiResponse[ConversationDetailData],
    summary="对话详情",
    description="返回会话与全部消息，消息的 `parts` 为 AI SDK 原始结构。",
    responses={
        404: {"model": ErrorResponse, "description": "对话不存在"},
        503: {"model": ErrorResponse, "description": "对话数据库不可用"},
    },
)
def get_conversation(
    conversation_id: str,
    container: ApiContainer = Depends(get_container),
) -> dict:
    """读取会话详情。"""
    record = container.conversation_store.get_conversation(conversation_id)
    if record is None:
        raise ApiError("CONVERSATION_NOT_FOUND", "对话不存在或已删除", 404)
    return ok(_to_detail(record).model_dump())


@router.put(
    "/{conversation_id}/messages",
    response_model=ApiResponse[ReplaceMessagesData],
    summary="保存对话消息",
    description=(
        "用请求体中的消息整体替换该会话的消息。会话标题为空时，"
        "服务端用首条用户消息截断生成；已有标题不会被覆盖。"
    ),
    responses={
        404: {"model": ErrorResponse, "description": "对话不存在"},
        503: {"model": ErrorResponse, "description": "对话数据库不可用"},
    },
)
def replace_messages(
    conversation_id: str,
    payload: ReplaceMessagesRequest,
    container: ApiContainer = Depends(get_container),
) -> dict:
    """整份替换消息。"""
    messages = [
        MessageRecord(
            external_id=message.id,
            role=message.role,
            parts=message.parts,
            seq=index,
        )
        for index, message in enumerate(payload.messages)
    ]
    record = container.conversation_store.replace_messages(
        conversation_id,
        messages,
        title=derive_title(payload.messages),
    )
    if record is None:
        raise ApiError("CONVERSATION_NOT_FOUND", "对话不存在或已删除", 404)
    return ok(
        ReplaceMessagesData(
            conversation_id=record.id,
            title=record.title,
            message_count=len(record.messages),
        ).model_dump()
    )


@router.delete(
    "/{conversation_id}",
    summary="删除对话",
    description="删除会话及其全部消息。不存在时返回 404，便于前端区分「已删除」与「删失败」。",
    responses={
        404: {"model": ErrorResponse, "description": "对话不存在"},
        503: {"model": ErrorResponse, "description": "对话数据库不可用"},
    },
)
def delete_conversation(
    conversation_id: str,
    container: ApiContainer = Depends(get_container),
) -> dict:
    """删除会话。"""
    deleted = container.conversation_store.delete_conversation(conversation_id)
    if not deleted:
        raise ApiError("CONVERSATION_NOT_FOUND", "对话不存在或已删除", 404)
    logger.info("删除对话", conversation_id=conversation_id)
    return ok({"conversation_id": conversation_id, "deleted": True})


def derive_title(messages: list[ConversationMessage]) -> str:
    """由首条用户消息生成会话标题。

    去空白后按字符截断。之所以在后端做：前端音视频输入、命令行客户端
    都可能调这个接口，标题规则只应存在一处。
    """
    for message in messages:
        if message.role != "user":
            continue
        text = "".join(
            str(part.get("text", ""))
            for part in message.parts
            if part.get("type") == "text"
        ).strip()
        if not text:
            continue
        return (
            text if len(text) <= _TITLE_MAX_LENGTH else f"{text[:_TITLE_MAX_LENGTH]}…"
        )
    return ""


def _to_item(summary: ConversationSummary) -> ConversationItem:
    """摘要记录 → API 模型。"""
    return ConversationItem(
        id=summary.id,
        title=summary.title,
        created_at=summary.created_at,
        updated_at=summary.updated_at,
        message_count=summary.message_count,
    )


def _to_detail(record: ConversationRecord) -> ConversationDetailData:
    """详情记录 → API 模型。"""
    return ConversationDetailData(
        id=record.id,
        title=record.title,
        created_at=record.created_at,
        updated_at=record.updated_at,
        messages=[
            ConversationMessage(
                id=message.external_id,
                role=message.role,
                parts=message.parts,
            )
            for message in record.messages
        ],
    )
