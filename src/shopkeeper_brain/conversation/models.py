"""对话记录的 SQLAlchemy ORM 模型。

职责：把 `schema.sql` 里的两张表映射成 Python 类，供 Session 增删改查。

在分层中的位置：能力层 conversation 的持久化细节，只被 `postgres_store.py`
使用；API 层不应直接碰这些模型，否则又变回「到处拼 SQL」。

设计要点：
- **列定义必须与 `schema.sql` 一致**：建表不依赖本文件（见 schema.sql 的说明），
  这里只负责读写。漂移由 `tests/integration/test_conversation_store.py` 兜住 ——
  它会用真实 Postgres 跑完整闭环，列名或类型对不上会立刻失败。
- **关系配置 `cascade="all, delete-orphan"`**：删除会话时由 ORM 一并删除消息，
  与 DDL 里的 `ON DELETE CASCADE` 形成双保险（哪条路径删都能清干净）。
"""

from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """所有 ORM 模型的基类。"""


class ConversationModel(Base):
    """会话表。"""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    messages: Mapped[list["MessageModel"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="MessageModel.seq",
    )


class MessageModel(Base):
    """消息表。"""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    parts: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    conversation: Mapped[ConversationModel] = relationship(
        back_populates="messages",
    )
