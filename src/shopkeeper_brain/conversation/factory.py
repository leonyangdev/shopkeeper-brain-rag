"""对话记录存储工厂。

职责：按配置产出 `BaseConversationStore` 实现。

在分层中的位置：能力层 conversation 的装配点。API 层只调用本模块，
不 import 具体实现类 —— 与 storage/factory 的分工一致。
"""

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.conversation.base import BaseConversationStore
from shopkeeper_brain.conversation.postgres_store import PostgresConversationStore


def build_conversation_store(settings: Settings) -> BaseConversationStore:
    """构造对话记录存储。

    目前只有 PostgreSQL 一种实现，因此没有注册表。保留工厂函数的意义在于：
    调用方依赖的是「能产出 store」这件事，将来换实现（比如加只读副本或
    嵌入式 SQLite）只需改这里，不影响 api/deps.py。
    """
    return PostgresConversationStore(
        settings.postgres_dsn,
        echo=settings.postgres_echo,
    )
