"""上下文质量评估节点。

职责：判定本轮上下文是否足够回答，写出路由需要的 `quality_passed`，
并在不合格时把失败原因整理成下一轮改写的提示。

在分层中的位置：编排层 `orchestration/nodes/`。

设计要点：
- **为什么这里只判定不路由**：路由是图结构（`edges.py`），判定是业务逻辑。
  把两者混在节点里会让「重试上限」藏在节点内部，单测只能靠跑完整图来验证。
  分开后，`route_after_evaluation` 是纯函数，可以单独断言每一个分支。
- **为什么把原因写进 `query_hint`**：重试改写要「按失败原因修正」。没有提示
  的第二次改写等于把同一个问题再问一遍，检索结果通常不变，白白消耗一次
  LLM 调用 —— 这也是很多自修正实现「重试无用」的真实原因。
"""

from typing import Any

from shopkeeper_brain.orchestration.nodes.base import BaseNode
from shopkeeper_brain.orchestration.state import (
    STATUS_PASSED,
    STATUS_RETRYING,
    AgentRunContext,
    AgentState,
)


class EvaluateContextNode(BaseNode):
    """评估上下文质量并生成重试提示。"""

    name = "evaluate_context"

    def run(self, state: AgentState, context: AgentRunContext) -> dict[str, Any]:
        """打分并写出判定结果。

        Args:
            state: 当前状态，读取 `question`。
            context: 运行期上下文，读取 `rank`（上下文与精排是否生效）。

        Returns:
            `quality_score` / `quality_passed` / `quality_reasons` /
            `query_hint` / `status`。达标为 `passed`，否则为 `retrying`
            （是否真的重试由路由决定）。
        """
        rank = context.rank
        contexts = rank.contexts if rank is not None else ()
        quality = context.quality.evaluate(
            state.get("question", ""),
            contexts,
            rerank_applied=bool(rank and rank.rerank_applied),
        )
        return {
            "quality_score": quality.score,
            "quality_passed": quality.passed,
            "quality_reasons": list(quality.reasons),
            "query_hint": quality.as_hint(),
            "status": STATUS_PASSED if quality.passed else STATUS_RETRYING,
        }

    def describe_inputs(
        self,
        state: AgentState,
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输入摘要：上下文条数与首条分数。"""
        rank = context.rank
        return {
            "attempt": int(state.get("attempts", 0)),
            "contexts": len(rank.contexts) if rank else 0,
            "rerank_applied": bool(rank and rank.rerank_applied),
        }

    def describe_outputs(
        self,
        update: dict[str, Any],
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输出摘要：分数、是否达标、失败原因。"""
        return {
            "quality_score": update.get("quality_score"),
            "quality_passed": update.get("quality_passed"),
            "quality_reasons": update.get("quality_reasons"),
        }
