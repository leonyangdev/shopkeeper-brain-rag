-- 对话记录表结构。
--
-- 为什么手写 DDL 而不是 Base.metadata.create_all()：
-- 表结构是长期契约，`create_all` 只能建新表，不能表达「加索引」「改约束」
-- 这类演进，容易让人误以为模型改了库里就跟着变。显式 SQL 便于 review，
-- 也能直接在生产执行。ORM 模型与这里的列必须一一对应，漂移由集成测试兜住。

CREATE TABLE IF NOT EXISTS conversations (
    id UUID PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 侧边栏永远按最近更新倒序取前 N 条，没有这个索引会退化成全表排序。
CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
    ON conversations (updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id UUID PRIMARY KEY,
    conversation_id UUID NOT NULL
        REFERENCES conversations (id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    -- 直接存 AI SDK 的 parts 数组：后端只是搬运工，不为传输格式再造领域模型。
    parts JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    -- 同一会话内顺序号唯一：整份替换时若前端传重了 seq，这里会直接报错，
    -- 而不是悄悄存下两条顺序相同的消息。
    CONSTRAINT uq_messages_conversation_seq UNIQUE (conversation_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages (conversation_id, seq);