"""进程级会话检查点。

职责：为 LangGraph 提供按 `thread_id` 隔离的状态存储，使多轮追问能读到
上一轮的问答历史。

在分层中的位置：编排层 `orchestration/`。

设计要点：
- **为什么用 `InMemorySaver` 而不是先上 Redis/Postgres**：阶段 6 的验证目标
  是「Checkpointer 接通后多轮确实受益」，不是「持久化存储选型」。
  内存实现零依赖、可单测；换成持久化后端只需替换这一个函数，
  图的定义与节点代码完全不动（都在 `compile(checkpointer=...)` 这一处接缝）。
  代价是进程重启后历史丢失，这一点在文档里写清楚，不假装它能跨进程。
- **为什么是进程级单例**：检查点按 `thread_id` 存。若每次装配流水线都新建
  一个 saver，上一个请求写的历史在下一个请求里就查不到了 ——
  多轮记忆会「看起来接上了但永远读不到上一轮」。
- **为什么空 `thread_id` 要生成随机值**：单轮请求（评测、curl）不应该因为
  没传会话 ID 就报错，但也不能共用一个默认 ID —— 否则所有单轮请求会互相
  串历史，答案受无关问题污染。
"""

from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

_checkpointer: InMemorySaver | None = None


def get_checkpointer() -> InMemorySaver:
    """返回进程级检查点实例。

    Returns:
        可传给 `StateGraph.compile(checkpointer=...)` 的实例。
    """
    global _checkpointer
    if _checkpointer is None:
        # 显式指定 serde 而不是用默认值：默认序列化器允许 pickle 任意对象，
        # 一旦有人把领域对象塞进状态，问题会被推迟到换后端时才暴露。
        # 这里只允许 JSON 友好的类型，配合 `state.py` 的「状态只放原始类型」
        # 约束，让违规在开发期就暴露。
        _checkpointer = InMemorySaver(serde=JsonPlusSerializer())
    return _checkpointer


def resolve_thread_id(thread_id: str) -> str:
    """规范化会话 ID。

    Args:
        thread_id: 调用方传入的会话 ID，允许为空。

    Returns:
        非空会话 ID。为空时生成一次性随机值，保证「无会话」请求之间
        不会共享历史。
    """
    return thread_id.strip() or f"ephemeral-{uuid4().hex}"


def reset_checkpointer() -> None:
    """丢弃全部检查点。测试用，避免用例之间互相污染历史。"""
    global _checkpointer
    _checkpointer = None
