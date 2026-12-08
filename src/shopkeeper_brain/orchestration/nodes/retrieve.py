"""多路召回节点。

职责：按开关执行这一轮的全部召回，把结果暂存到运行期上下文。

在分层中的位置：编排层 `orchestration/nodes/`。

设计要点：
- **为什么结果只放运行期上下文、状态里只留计数**：召回结果是
  `RetrievedChunk` 列表，进 Checkpointer 会导致序列化告警；
  而下游的排序节点与调用方都通过上下文取，状态里没有它也不会丢失信息。
- **为什么这里不做任何重试判断**：重试的唯一依据是上下文质量，
  由 `evaluate_context` 统一判定。召回节点若也按「结果太少」自行重试，
  两条重试规则会互相抵消 —— 例如召回很少但精排分数很高时，
  召回节点会误判并消耗掉重试预算。
"""

from typing import Any

from shopkeeper_brain.orchestration.nodes.base import BaseNode
from shopkeeper_brain.orchestration.state import AgentRunContext, AgentState


class RetrieveNode(BaseNode):
    """执行一轮多路召回。"""

    name = "retrieve"

    def run(self, state: AgentState, context: AgentRunContext) -> dict[str, Any]:
        """调用召回契约并暂存结果。

        Args:
            state: 当前状态，读取 `question` 与 `retrieval_query`。
            context: 运行期上下文，写入 `recall`。

        Returns:
            空更新：召回结果不进入 Checkpointer，状态无需变化。
        """
        context.recall = context.services.recall(
            state.get("question", ""),
            state.get("retrieval_query", "") or state.get("question", ""),
        )
        return {}

    def describe_inputs(
        self,
        state: AgentState,
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输入摘要：本轮查询。"""
        return {
            "attempt": int(state.get("attempts", 0)),
            "query": state.get("retrieval_query", ""),
        }

    def describe_outputs(
        self,
        update: dict[str, Any],
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输出摘要：各路候选数与总耗时。

        召回结果本身在上下文里，状态里看不到，因此摘要必须在这里补齐 ——
        否则轨迹会显示「retrieve 完成但没有任何输出」，无法定位
        「是召回为空还是某一路挂了」。
        """
        if context.recall is None:
            return {"recall": "none"}
        return {
            "total": sum(len(items) for items in context.recall.results.values()),
            "by_source": {
                str(source): len(items)
                for source, items in context.recall.results.items()
            },
            "elapsed_ms": context.recall.elapsed_ms,
        }
