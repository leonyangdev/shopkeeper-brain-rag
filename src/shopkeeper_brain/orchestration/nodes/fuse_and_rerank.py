"""融合与精排节点。

职责：把这一轮的多路召回融合、精排、截断成送入 Prompt 的上下文，
并做图谱增强。

在分层中的位置：编排层 `orchestration/nodes/`。

设计要点：
- **为什么融合与精排合成一个节点**：两者之间没有分支 —— 融合的产物必然
  进入精排（或走开关决定的透传）。拆成两个节点只会多一次状态往返，
  而且中间结果（融合候选）对图没有任何决策价值。
  调试页要看的「融合后 / 精排后」明细由 `RankOutcome` 一并带回。
- **为什么结果不进状态**：`RankOutcome` 里有完整的 `RetrievedChunk` 列表，
  理由同召回节点：Checkpointer 只存轻量状态。
"""

from typing import Any

from shopkeeper_brain.orchestration.contracts import RecallOutcome
from shopkeeper_brain.orchestration.nodes.base import BaseNode
from shopkeeper_brain.orchestration.state import AgentRunContext, AgentState


class FuseAndRerankNode(BaseNode):
    """融合、精排并构建上下文。"""

    name = "fuse_and_rerank"

    def run(self, state: AgentState, context: AgentRunContext) -> dict[str, Any]:
        """调用排序契约并暂存结果。

        Args:
            state: 当前状态，读取 `question`。
            context: 运行期上下文，读取 `recall`、写入 `rank`。

        Returns:
            空更新。
        """
        context.rank = context.services.rank(
            state.get("question", ""),
            context.recall if context.recall is not None else RecallOutcome(),
        )
        return {}

    def describe_inputs(
        self,
        state: AgentState,
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输入摘要：本轮候选总数。"""
        recall = context.recall
        return {
            "attempt": int(state.get("attempts", 0)),
            "candidates": (
                sum(len(items) for items in recall.results.values()) if recall else 0
            ),
        }

    def describe_outputs(
        self,
        update: dict[str, Any],
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输出摘要：融合方法、精排是否生效、上下文条数与各阶段耗时。"""
        rank = context.rank
        if rank is None:
            return {"rank": "none"}
        return {
            "method": rank.method,
            "rerank_applied": rank.rerank_applied,
            "rerank_candidates": rank.rerank_candidates,
            "contexts": len(rank.contexts),
            "top_score": round(rank.top_score, 4),
            "fusion_ms": rank.fusion_ms,
            "rerank_ms": rank.rerank_ms,
            "context_ms": rank.context_ms,
            "augment_ms": rank.augment_ms,
        }
