"""对话记录的 PostgreSQL 实现。

职责：用 SQLAlchemy 2.0 的 Session 读写 `conversations` / `messages`。

在分层中的位置：能力层 conversation 的具体实现，实现
`BaseConversationStore` 契约；具体用哪个实现由 `factory.py` 决定。

设计要点：
- **会话工厂而不是共享 Session**：Session 不是线程安全的，FastAPI 会把同步
  路由丢进线程池，多个请求会并发访问同一个 store。每次操作 `with
  self._session_factory() as session` 开一个短事务，既是线程安全的，
  也不会因为一个请求的异常把连接留在脏状态。
- **`pool_pre_ping=True`**：本地 Postgres 常被 docker compose 重启，连接池里
  的死连接会在下一次请求时报错。预检查让 SQLAlchemy 自动换新连接，
  而不是把「连接已断开」这种底层错误抛给前端。
- **建表在构造时执行**：`CREATE TABLE IF NOT EXISTS` 是幂等的，代价只有一次
  往返；换来的是「起服务即建表」，不需要单独记一条初始化命令。
"""

from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from sqlalchemy import create_engine, delete, func, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from shopkeeper_brain.conversation.base import (
    BaseConversationStore,
    ConversationRecord,
    ConversationSummary,
    MessageRecord,
)
from shopkeeper_brain.conversation.models import Base, ConversationModel, MessageModel
from shopkeeper_brain.exceptions import ConversationError
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class PostgresConversationStore(BaseConversationStore):
    """基于 PostgreSQL 的对话记录存储。"""

    def __init__(self, dsn: str, *, echo: bool = False) -> None:
        """连接数据库并确保表存在。

        Args:
            dsn: SQLAlchemy URL，如
                `postgresql+psycopg://user:pass@localhost:5432/db`。
            echo: 是否把 SQL 打到日志，排查 ORM 行为时临时打开。

        Raises:
            ConversationError: 数据库不可达或建表失败。构造期失败比运行期
                失败更好定位 —— 启动日志里就能看到问题。
        """
        self._engine = create_engine(
            dsn,
            echo=echo,
            pool_pre_ping=True,
            # 本地开发连的是同一台机器，连接池不需要很大；限制上限可以
            # 在误配（比如多 worker 各开 10 个）时更早暴露连接数问题。
            pool_size=5,
            max_overflow=5,
        )
        self._session_factory = sessionmaker(
            bind=self._engine,
            expire_on_commit=False,
        )
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        """执行 `schema.sql`。

        为什么按分号切分逐条执行：SQLAlchemy 默认走扩展协议，一次只能执行
        一条语句。切分后必须**逐行剔除注释**而不是「以 -- 开头就整条丢弃」——
        注释通常紧跟在上一句的分号后面，会成为下一条语句的开头，整条丢弃
        会把建表语句一起扔掉。schema 里没有函数体或美元引用，按分号切分
        是安全的；若将来引入 `DO $$ ... $$`，需改用原生连接的 `execute`。
        """
        statements = _split_statements(_SCHEMA_PATH.read_text(encoding="utf-8"))
        try:
            with self._engine.begin() as connection:
                for statement in statements:
                    connection.exec_driver_sql(statement)
        except SQLAlchemyError as error:
            raise ConversationError(f"对话记录建表失败：{error}") from error
        logger.info("对话记录表已就绪", tables=len(Base.metadata.tables))

    def list_conversations(self, *, limit: int = 100) -> list[ConversationSummary]:
        """按最近更新倒序列出会话及其消息数。"""
        statement = (
            select(
                ConversationModel.id,
                ConversationModel.title,
                ConversationModel.created_at,
                ConversationModel.updated_at,
                func.count(MessageModel.id).label("message_count"),
            )
            .outerjoin(
                MessageModel,
                MessageModel.conversation_id == ConversationModel.id,
            )
            .group_by(ConversationModel.id)
            .order_by(ConversationModel.updated_at.desc())
            .limit(limit)
        )
        try:
            with self._session_factory() as session:
                rows = session.execute(statement).all()
        except SQLAlchemyError as error:
            raise ConversationError(f"读取对话列表失败：{error}") from error
        return [
            ConversationSummary(
                id=row.id,
                title=row.title,
                created_at=row.created_at,
                updated_at=row.updated_at,
                message_count=row.message_count,
            )
            for row in rows
        ]

    def create_conversation(self, title: str = "") -> ConversationRecord:
        """新建空会话。"""
        model = ConversationModel(id=str(uuid4()), title=title)
        try:
            with self._session_factory() as session:
                session.add(model)
                session.commit()
                session.refresh(model)
                # 转换必须在会话内完成：`_to_record` 会读 `messages` 关系，
                # 离开 with 块后对象已 detached，lazy load 会直接抛异常。
                return _to_record(model)
        except SQLAlchemyError as error:
            raise ConversationError(f"新建对话失败：{error}") from error

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        """读取会话与全部消息。"""
        try:
            with self._session_factory() as session:
                model = session.get(ConversationModel, conversation_id)
                if model is None:
                    return None
                # 在会话仍打开时完成 ORM 对象到不可变记录的转换：
                # 离开 with 块后 lazy load 会报 DetachedInstanceError。
                return _to_record(model)
        except SQLAlchemyError as error:
            raise ConversationError(f"读取对话失败：{error}") from error

    def replace_messages(
        self,
        conversation_id: str,
        messages: Sequence[MessageRecord],
        *,
        title: str | None = None,
    ) -> ConversationRecord | None:
        """整体替换会话消息。

        先在同一个事务里删除旧消息再插入新消息：整份替换语义下没有「保留
        某几条」的需求，逐条 diff 只会增加出错的路径。
        """
        try:
            with self._session_factory() as session:
                conversation = session.get(ConversationModel, conversation_id)
                if conversation is None:
                    return None

                session.execute(
                    delete(MessageModel).where(
                        MessageModel.conversation_id == conversation_id
                    )
                )
                session.add_all(
                    [
                        MessageModel(
                            id=str(uuid4()),
                            conversation_id=conversation_id,
                            seq=message.seq,
                            role=message.role,
                            parts=message.parts,
                        )
                        for message in messages
                    ]
                )
                updates: dict[str, object] = {"updated_at": func.now()}
                # 只在标题为空时补：用户手动改过的标题不能被下一轮对话冲掉。
                if title and not conversation.title:
                    updates["title"] = title
                session.execute(
                    update(ConversationModel)
                    .where(ConversationModel.id == conversation_id)
                    .values(**updates)
                )
                session.commit()
                session.refresh(conversation)
                return _to_record(conversation)
        except SQLAlchemyError as error:
            raise ConversationError(f"保存对话失败：{error}") from error

    def delete_conversation(self, conversation_id: str) -> bool:
        """删除会话；消息由外键的 ON DELETE CASCADE 一并清理。"""
        try:
            with self._session_factory() as session:
                result = session.execute(
                    delete(ConversationModel).where(
                        ConversationModel.id == conversation_id
                    )
                )
                session.commit()
                return bool(result.rowcount)
        except SQLAlchemyError as error:
            raise ConversationError(f"删除对话失败：{error}") from error

    def ping(self) -> bool:
        """探测连接。健康检查调用，任何异常都折算成 False。"""
        try:
            with self._session_factory() as session:
                session.execute(select(1))
            return True
        except SQLAlchemyError:
            return False

    def close(self) -> None:
        """释放连接池。"""
        self._engine.dispose()
        logger.info("对话记录连接池已关闭")


def _split_statements(sql: str) -> list[str]:
    """按分号切分 DDL，并剔除整行注释。

    只处理「整行注释」（行首为 `--`）；`schema.sql` 里没有行尾注释，
    因此不做更复杂的词法分析。若将来需要，应换成真正的 SQL 解析器，
    而不是在这段正则上加补丁。
    """
    statements: list[str] = []
    for chunk in sql.split(";"):
        lines = [
            line for line in chunk.splitlines() if not line.strip().startswith("--")
        ]
        statement = "\n".join(lines).strip()
        if statement:
            statements.append(statement)
    return statements


def _to_record(model: ConversationModel) -> ConversationRecord:
    """ORM 对象 → 不可变记录。"""
    return ConversationRecord(
        id=model.id,
        title=model.title,
        created_at=model.created_at,
        updated_at=model.updated_at,
        messages=tuple(
            MessageRecord(
                external_id=message.id,
                role=message.role,
                parts=list(message.parts or []),
                seq=message.seq,
            )
            for message in sorted(model.messages, key=lambda item: item.seq)
        ),
    )
