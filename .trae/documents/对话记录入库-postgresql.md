# 对话记录入库（PostgreSQL + SQLAlchemy ORM）

## Context

对话记录目前存在前端 `localStorage`（`frontend/lib/conversations.ts`）：换浏览器、清缓存、
多端访问都会丢，也不便于后续做统计与运维。使用者要求把对话记录真正入库，并明确期望
「写 SQL 建表 + ORM 模型 + Session 增删改查」，PostgreSQL 实例通过 docker-compose 提供。

已确认的决策：
- 驱动与访问方式：**SQLAlchemy 2.0 ORM + Session**，建表用**手写 SQL**（`schema.sql`），
  启动时幂等执行，不引入 Alembic。
- 实例来源：**docker-compose.infra.yml 新增 postgres 服务**（带数据卷）。
- 表结构：**conversations + messages 两表**，消息的 AI SDK 部件存 `jsonb`。

## 基础设施

- `docker-compose.infra.yml`：新增 `postgres:16-alpine`，`POSTGRES_USER/PASSWORD/DB`
  与端口 `5432` 走环境变量，挂 `postgres_data` 数据卷，加 `pg_isready` 健康检查。
- `.env.example` / `config/settings.py`：新增 `postgres_dsn`
  （形如 `postgresql+psycopg://shopkeeper:shopkeeper@localhost:5432/shopkeeper`）
  与 `postgres_echo`。
- 依赖：`uv add "sqlalchemy>=2.0" "psycopg[binary]>=3.1"`。

## 后端

### 1. 新增能力模块 `src/shopkeeper_brain/conversation/`（遵循 base / 实现 / factory 三段式）
- `base.py`：`BaseConversationStore` 抽象基类 + `@dataclass(frozen=True)` 的
  `ConversationRecord`、`MessageRecord`（`id` / `role` / `parts` / `seq`）。
- `models.py`：SQLAlchemy 2.0 声明式模型 `ConversationModel`、`MessageModel`，
  与 `schema.sql` 一一对应（注释说明为什么手写 DDL 而不是 `metadata.create_all`：
  表结构是契约，显式 SQL 便于 review 与在生产手工变更）。
- `schema.sql`：`CREATE TABLE IF NOT EXISTS conversations / messages`，
  `messages.conversation_id` 外键 `ON DELETE CASCADE`，`(conversation_id, seq)` 唯一索引，
  `conversations.updated_at` 索引。
- `postgres_store.py`：`PostgresConversationStore` —— 引擎 + `sessionmaker`，
  实现 `list_conversations` / `create_conversation` / `get_conversation` /
  `replace_messages` / `delete_conversation` / `close`；启动时执行 `schema.sql`。
- `factory.py`：`build_conversation_store(settings)`。

### 2. API 层
- `api/routers/conversations.py`（新）：
  - `GET /api/v1/conversations`：列表（按 `updated_at` 倒序，含 `message_count`）
  - `POST /api/v1/conversations`：新建空对话，返回 `conversation_id`
  - `GET /api/v1/conversations/{id}`：返回会话与全部消息（`external_id` / `role` / `parts`）
  - `PUT /api/v1/conversations/{id}/messages`：整份替换消息列表（幂等），
    标题由服务端从首条用户提问截断生成
  - `DELETE /api/v1/conversations/{id}`
  - 路由用同步 `def`：FastAPI 会把它放进线程池，Session 的阻塞调用不会卡事件循环
    （与 `chat.py` 用线程泵同理，写进 docstring）。
- `api/deps.py`：`ApiContainer` 增加惰性 `conversation_store` 属性，`close()` 关闭引擎。
- `api/schemas.py`：新增 `ConversationItem`、`ConversationListData`、`ConversationDetail`、
  `CreateConversationData`、`ReplaceMessagesRequest`、`ReplaceMessagesData`。
- `api/routers/health.py`：健康检查增加 PostgreSQL 连通性。
- 数据库异常统一映射为 `ApiError("CONVERSATION_STORE_UNAVAILABLE", …, 503)`。

### 3. 测试
- `tests/unit/test_conversations_router.py`：用替身 store 覆盖 5 个路由与 404/503 错误壳。
- `tests/unit/test_api_app.py`：`FakeContainer` 补 `conversation_store`。
- `tests/integration/test_conversation_store.py`：连真实 Postgres（DSN 不可用时 skip），
  覆盖 建表 → 新建 → 替换消息 → 列表 → 详情 → 删除 的闭环，并断言标题生成。

## 前端

- `frontend/lib/conversations.ts` 改为 **API 驱动的外部 store**（仍用
  `useSyncExternalStore`）：`useConversations()` 提供列表、当前会话与加载/错误状态；
  动作 `ensureConversation` / `createConversation` / `setActiveConversation` /
  `saveMessages` / `deleteConversation` 全部走后端接口；当前会话 ID 仍存 localStorage
  以便刷新后恢复选中项。
- `frontend/lib/api.ts`：新增对应请求封装，沿用 `request<T>` 与 `describeError`。
- `frontend/app/page.tsx`：会话详情加载完成后才挂载 `ChatSession`（避免闪空态）；
  消息变更后防抖 400ms 调 `PUT …/messages`；保存失败只提示不阻塞聊天。
- `frontend/components/app-shell.tsx`：列表来自 store，补充加载中与失败提示；
  「新对话」调创建接口；删除调删除接口。

## 验证

- `uv run ruff format src tests && uv run ruff check src tests && uv run pytest -q`
- 起 `docker compose -f docker-compose.infra.yml up -d postgres` 后跑
  `uv run pytest -q tests/integration/test_conversation_store.py`
- `cd frontend && npm run typecheck && npm run build`
- Trae 浏览器实测：新建对话 → 提问 → 左侧出现标题；刷新页面会话仍在；
  切换历史会话能还原消息与引用；删除会话后列表更新；停掉 Postgres 时问答仍可用
  且给出明确提示。

## 风险与取舍

- 消息由前端在每轮结束后整份回写（而不是后端在 chat 流里落库）：实现简单、
  失败不影响问答；代价是标签页在流式过程中被关闭时这一轮不会入库。
- `jsonb` 直接存 AI SDK 的 `parts`：前端无需做协议映射，但表结构与前端协议耦合，
  协议升级要靠 `parts` 的兼容性保证。
- 手写 DDL 与 ORM 模型可能漂移，因此用集成测试把两者绑在一起。
