"""查询改写节点。

职责：调用能力的改写契约，产出本轮实际用于召回的查询，并登记轮次。

在分层中的位置：编排层 `orchestration/nodes/`。

设计要点：
- **为什么轮次由改写节点 +1 而不是召回节点**：计数语义是「这是第几轮查询」。
  重试时先回到改写，若计数放在召回节点，「改写失败后中断」会让轮次与
  实际查询次数不一致，重试上限的判断就会偏。
- **为什么重试时即使 `enable_query_rewrite=false` 也要改写**：无条件改写
  在阶段 3 实测无收益，所以 E 组的开关默认关闭；但自修正环里的改写是
  「按失败原因定向修正」，不是「每轮都无条件改写」。这个区别在文档里
  写清楚，避免把 H 组的增益误读成「改写终于有用了」。
"""

from typing import Any

from shopkeeper_brain.orchestration.nodes.base import BaseNode
from shopkeeper_brain.orchestration.state import (
    STATUS_RUNNING,
    AgentRunContext,
    AgentState,
)


class RewriteNode(BaseNode):
    """执行查询理解并推进轮次。"""

    name = "rewrite"

    def run(self, state: AgentState, context: AgentRunContext) -> dict[str, Any]:
        """改写查询。

        Args:
            state: 当前状态，读取 `question` / `history` / `query_hint`。
            context: 运行期上下文，用于取能力与截断历史。

        Returns:
            `attempts`（新轮次）、`retrieval_query`、改写生效标记与
            累计 `llm_calls`。
        """
        attempt = int(state.get("attempts", 0)) + 1
        question = state.get("question", "")
        outcome = context.services.rewrite(
            question,
            history=context.trimmed_history(state.get("history")),
            hint=state.get("query_hint", ""),
            attempt=attempt,
        )
        return {
            "attempts": attempt,
            "retrieval_query": outcome.query,
            "rewrite_applied": outcome.applied_rewrite,
            "rewrite_hyde_applied": outcome.applied_hyde,
            "llm_calls": int(state.get("llm_calls", 0)) + outcome.llm_calls,
            "status": STATUS_RUNNING,
        }

    def describe_inputs(
        self,
        state: AgentState,
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输入摘要：问题长度、历史轮数、上一轮失败提示。"""
        return {
            "question_length": len(state.get("question", "")),
            "next_attempt": int(state.get("attempts", 0)) + 1,
            "history_turns": len(state.get("history", [])) // 2,
            "hint": state.get("query_hint", ""),
        }

    def describe_outputs(
        self,
        update: dict[str, Any],
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输出摘要：新查询的前 60 字足够判断「改写到哪个方向」。"""
        query = str(update.get("retrieval_query", ""))
        return {
            "attempts": update.get("attempts"),
            "retrieval_query_preview": query[:60],
            "applied_rewrite": update.get("rewrite_applied"),
            "applied_hyde": update.get("rewrite_hyde_applied"),
            "llm_calls": update.get("llm_calls"),
        }
