"""对话记录存储的抽象契约。

职责：定义「对话会话 + 消息」的读写接口，供 API 层依赖。

在分层中的位置：能力层 conversation，与 storage 平级 —— storage 管检索用的
向量与对象存储，conversation 管业务侧的历史记录，两者生命周期与故障影响
完全不同（对话库挂了不影响问答），因此不塞进同一个模块。

设计要点：
- **消息整份替换而不是逐条追加**：前端持有完整消息数组（AI SDK 的 `parts`
  结构），一轮对话结束后整份回写。这样前端不需要维护「哪些消息已入库」
  的映射，重试也不会产生重复消息。
- **`parts` 用 `dict` 而不是领域模型**：它是 AI SDK 的传输格式，后端只是
  搬运工。为它建一套领域模型只会增加一层容易漂移的映射。
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class MessageRecord:
    """一条消息。

    Attributes:
        external_id: 前端生成的消息 ID。保留它是为了让 React 的 key 与
            流式过程中的临时 ID 在刷新后仍然一致。
        role: `user` / `assistant` / `system`。
        parts: AI SDK 的消息部件数组，原样存取。
        seq: 会话内的顺序号，从 0 开始。
    """

    external_id: str
    role: str
    parts: list[dict[str, Any]]
    seq: int


@dataclass(frozen=True)
class ConversationSummary:
    """列表页用的会话摘要，不含消息正文。"""

    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int


@dataclass(frozen=True)
class ConversationRecord:
    """会话详情，含全部消息。"""

    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: tuple[MessageRecord, ...]


class BaseConversationStore(ABC):
    """对话记录存储契约。"""

    @abstractmethod
    def list_conversations(self, *, limit: int = 100) -> list[ConversationSummary]:
        """按最近更新倒序列出会话。

        Args:
            limit: 返回条数上限。列表页不需要全量数据，限制上限可以避免
                会话越积越多时首屏请求越来越慢。
        """

    @abstractmethod
    def create_conversation(self, title: str = "") -> ConversationRecord:
        """新建一个空会话。

        Args:
            title: 初始标题。为空时由前端首次保存消息时补上。
        """

    @abstractmethod
    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        """读取会话与全部消息；不存在时返回 None。"""

    @abstractmethod
    def replace_messages(
        self,
        conversation_id: str,
        messages: Sequence[MessageRecord],
        *,
        title: str | None = None,
    ) -> ConversationRecord | None:
        """用给定消息整体替换会话内容。

        Args:
            conversation_id: 会话 ID。
            messages: 完整消息列表，`seq` 由调用方保证连续。
            title: 非空且会话当前标题为空时用于补标题。已有标题不覆盖 ——
                否则用户手动改过的标题会在下一轮对话被冲掉。

        Returns:
            更新后的会话；会话不存在时返回 None。
        """

    @abstractmethod
    def delete_conversation(self, conversation_id: str) -> bool:
        """删除会话及其消息，返回是否真的删掉了记录。"""

    @abstractmethod
    def ping(self) -> bool:
        """探测存储是否可用。健康检查用，不应抛异常。"""

    @abstractmethod
    def close(self) -> None:
        """释放连接池。应用关闭时调用。"""
