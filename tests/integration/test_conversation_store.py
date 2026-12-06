"""对话记录存储的集成测试。

覆盖重点：
- `schema.sql` 能被真实 PostgreSQL 执行，且与 ORM 模型的列对得上。
- 新建 → 替换消息 → 列表 → 详情 → 删除 的完整闭环。
- 标题只补一次；重复保存不产生重复消息（整份替换的幂等性）。

这些检查依赖真实 PostgreSQL，因此标记为 integration；
`make test` 不跑，需要显式执行
`uv run pytest tests/integration -m integration`。
"""

from uuid import uuid4

import pytest
from sqlalchemy.exc import SQLAlchemyError

from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.conversation.base import MessageRecord
from shopkeeper_brain.conversation.postgres_store import PostgresConversationStore
from shopkeeper_brain.exceptions import ConversationError

pytestmark = pytest.mark.integration


@pytest.fixture
def store() -> PostgresConversationStore:
    """连真实数据库；不可用时跳过而不是失败。"""
    settings = get_settings()
    try:
        store = PostgresConversationStore(settings.postgres_dsn)
    except (ConversationError, SQLAlchemyError) as error:
        pytest.skip(f"PostgreSQL 不可用，跳过集成测试：{error}")
    if not store.ping():
        store.close()
        pytest.skip("PostgreSQL 不可用，跳过集成测试")
    yield store
    store.close()


def _message(text: str, *, role: str = "user", seq: int = 0) -> MessageRecord:
    """构造一条文本消息。"""
    return MessageRecord(
        external_id=str(uuid4()),
        role=role,
        parts=[{"type": "text", "text": text}],
        seq=seq,
    )


def test_conversation_lifecycle(store: PostgresConversationStore) -> None:
    """建表、写入、读取、删除的完整闭环。"""
    created = store.create_conversation()
    try:
        assert created.title == ""
        assert store.get_conversation(created.id) is not None

        messages = [
            _message("华为显示器 B3-241H 有哪些接口？", seq=0),
            _message("有 HDMI 与 DP 接口。", role="assistant", seq=1),
        ]
        saved = store.replace_messages(
            created.id,
            messages,
            title="华为显示器 B3-241H 有哪些接口？",
        )

        assert saved is not None
        assert saved.title == "华为显示器 B3-241H 有哪些接口？"
        assert [message.seq for message in saved.messages] == [0, 1]
        assert saved.messages[1].parts[0]["text"] == "有 HDMI 与 DP 接口。"

        listed = store.list_conversations()
        assert any(item.id == created.id and item.message_count == 2 for item in listed)
    finally:
        assert store.delete_conversation(created.id) is True
    assert store.get_conversation(created.id) is None


def test_replace_messages_is_idempotent(store: PostgresConversationStore) -> None:
    """重复执行同样的替换不应产生重复消息。"""
    created = store.create_conversation()
    try:
        messages = [_message("同一份消息", seq=0)]
        store.replace_messages(created.id, messages, title="同一份消息")
        second = store.replace_messages(created.id, messages, title="同一份消息")

        assert second is not None
        assert len(second.messages) == 1
        assert second.title == "同一份消息"
    finally:
        store.delete_conversation(created.id)


def test_existing_title_is_kept(store: PostgresConversationStore) -> None:
    """已有标题不会被后续保存覆盖。"""
    created = store.create_conversation()
    try:
        store.replace_messages(created.id, [_message("第一问", seq=0)], title="第一问")
        updated = store.replace_messages(
            created.id,
            [_message("第一问", seq=0), _message("第二问", seq=1)],
            title="第二问",
        )

        assert updated is not None
        assert updated.title == "第一问"
    finally:
        store.delete_conversation(created.id)


def test_delete_missing_conversation_returns_false(
    store: PostgresConversationStore,
) -> None:
    """删除不存在的会话返回 False，交给路由翻译成 404。"""
    assert store.delete_conversation(str(uuid4())) is False
