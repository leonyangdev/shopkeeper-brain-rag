"""对话记录路由的契约测试。

用内存替身替代 PostgreSQL，重点验证：响应壳、标题生成规则、整份替换的
顺序号、404 语义。真实 SQL 的正确性由集成测试覆盖。
"""

from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from shopkeeper_brain.api.app import create_app
from shopkeeper_brain.api.deps import ApiContainer
from shopkeeper_brain.api.routers.conversations import derive_title
from shopkeeper_brain.api.schemas import ConversationMessage
from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.conversation.base import (
    BaseConversationStore,
    ConversationRecord,
    ConversationSummary,
    MessageRecord,
)


class MemoryConversationStore(BaseConversationStore):
    """内存实现，行为与 PostgreSQL 版保持一致的语义。"""

    def __init__(self) -> None:
        self._records: dict[str, ConversationRecord] = {}

    def list_conversations(self, *, limit: int = 100) -> list[ConversationSummary]:
        records = sorted(
            self._records.values(),
            key=lambda record: record.updated_at,
            reverse=True,
        )
        return [
            ConversationSummary(
                id=record.id,
                title=record.title,
                created_at=record.created_at,
                updated_at=record.updated_at,
                message_count=len(record.messages),
            )
            for record in records[:limit]
        ]

    def create_conversation(self, title: str = "") -> ConversationRecord:
        now = datetime.now(UTC)
        record = ConversationRecord(
            id=f"conv-{len(self._records) + 1}",
            title=title,
            created_at=now,
            updated_at=now,
            messages=(),
        )
        self._records[record.id] = record
        return record

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        return self._records.get(conversation_id)

    def replace_messages(
        self,
        conversation_id: str,
        messages: list[MessageRecord],
        *,
        title: str | None = None,
    ) -> ConversationRecord | None:
        record = self._records.get(conversation_id)
        if record is None:
            return None
        updated = ConversationRecord(
            id=record.id,
            title=record.title or title or "",
            created_at=record.created_at,
            updated_at=datetime.now(UTC),
            messages=tuple(messages),
        )
        self._records[conversation_id] = updated
        return updated

    def delete_conversation(self, conversation_id: str) -> bool:
        return self._records.pop(conversation_id, None) is not None

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        self._records.clear()


class FakeContainer:
    """只提供对话存储的组合根替身。"""

    def __init__(self, settings: Settings, store: MemoryConversationStore) -> None:
        self.settings = settings
        self.conversation_store = store

    def close(self) -> None:
        self.conversation_store.close()


@pytest.fixture
def client() -> Iterator[TestClient]:
    """注入内存存储的测试客户端。"""
    settings = get_settings()
    app = create_app(
        settings,
        container=FakeContainer(settings, MemoryConversationStore()),
    )
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_create_then_list_conversation(client: TestClient) -> None:
    """新建后应出现在列表里，且响应走统一壳。"""
    created = client.post("/api/v1/conversations")
    assert created.status_code == 200
    conversation_id = created.json()["data"]["conversation_id"]

    listed = client.get("/api/v1/conversations")
    body = listed.json()
    assert body["code"] == "OK"
    assert [item["id"] for item in body["data"]["items"]] == [conversation_id]
    assert body["data"]["items"][0]["message_count"] == 0


def test_replace_messages_generates_title_and_keeps_order(
    client: TestClient,
) -> None:
    """首轮保存应生成标题，消息顺序与请求一致。"""
    conversation_id = client.post("/api/v1/conversations").json()["data"][
        "conversation_id"
    ]

    saved = client.put(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={
            "messages": [
                {
                    "id": "m1",
                    "role": "user",
                    "parts": [
                        {"type": "text", "text": "华为显示器 B3-241H 有哪些接口？"}
                    ],
                },
                {
                    "id": "m2",
                    "role": "assistant",
                    "parts": [{"type": "text", "text": "有 HDMI 与 DP 接口。"}],
                },
            ]
        },
    )

    assert saved.status_code == 200
    assert saved.json()["data"]["message_count"] == 2
    assert saved.json()["data"]["title"] == "华为显示器 B3-241H 有哪些接口？"

    detail = client.get(f"/api/v1/conversations/{conversation_id}").json()["data"]
    assert [message["id"] for message in detail["messages"]] == ["m1", "m2"]
    assert detail["messages"][1]["parts"][0]["text"] == "有 HDMI 与 DP 接口。"


def test_existing_title_is_not_overwritten(client: TestClient) -> None:
    """已有标题不能被下一轮对话冲掉。"""
    conversation_id = client.post("/api/v1/conversations").json()["data"][
        "conversation_id"
    ]
    first = {
        "messages": [
            {"id": "m1", "role": "user", "parts": [{"type": "text", "text": "第一问"}]}
        ]
    }
    client.put(f"/api/v1/conversations/{conversation_id}/messages", json=first)

    second = {
        "messages": [
            {"id": "m1", "role": "user", "parts": [{"type": "text", "text": "第一问"}]},
            {"id": "m2", "role": "user", "parts": [{"type": "text", "text": "第二问"}]},
        ]
    }
    updated = client.put(
        f"/api/v1/conversations/{conversation_id}/messages",
        json=second,
    )

    assert updated.json()["data"]["title"] == "第一问"


def test_missing_conversation_returns_404(client: TestClient) -> None:
    """不存在的会话必须给 404，而不是空数据。"""
    detail = client.get("/api/v1/conversations/not-exist")
    delete = client.delete("/api/v1/conversations/not-exist")
    put = client.put(
        "/api/v1/conversations/not-exist/messages",
        json={"messages": []},
    )

    assert detail.status_code == 404
    assert detail.json()["code"] == "CONVERSATION_NOT_FOUND"
    assert delete.status_code == 404
    assert put.status_code == 404


def test_delete_conversation_removes_it(client: TestClient) -> None:
    """删除后列表不再包含该会话。"""
    conversation_id = client.post("/api/v1/conversations").json()["data"][
        "conversation_id"
    ]

    assert client.delete(f"/api/v1/conversations/{conversation_id}").status_code == 200
    assert client.get("/api/v1/conversations").json()["data"]["items"] == []


def test_derive_title_truncates_long_question() -> None:
    """标题超过上限时截断并加省略号，避免侧边栏被撑开。"""
    messages = [
        ConversationMessage(
            id="m1",
            role="user",
            parts=[{"type": "text", "text": "一" * 40}],
        )
    ]

    title = derive_title(messages)

    assert len(title) == 25
    assert title.endswith("…")


def test_derive_title_ignores_assistant_only_history() -> None:
    """只有助手消息时标题为空，由前端显示「新对话」。"""
    messages = [
        ConversationMessage(
            id="m1",
            role="assistant",
            parts=[{"type": "text", "text": "你好"}],
        )
    ]

    assert derive_title(messages) == ""


def test_container_builds_conversation_store_lazily() -> None:
    """组合根在访问属性前不应连接数据库。"""
    container = ApiContainer(get_settings())

    assert container._conversation_store is None
