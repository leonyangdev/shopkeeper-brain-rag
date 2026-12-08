"""答案落地校验节点。

职责：检查答案是否真的落在检索到的资料上，把重合度写进状态与轨迹。

在分层中的位置：编排层 `orchestration/nodes/`。

设计要点：
- **为什么它是一道「观察闸门」而不是回退分支**：答案已经逐段流给了用户。
  流式协议没有「撤回已发送文本」的帧，此时若退回去重答，用户会看到
  前后两套互相矛盾的答案。真正能回退的位置只有「生成之前」——
  也就是 `evaluate_context` 那道闸门。
- **为什么仍然保留这个节点**：它是「幻觉率」的可观测抓手。重合度低不代
  表答案一定错（模型可能用同义改写），但重合度极低且大量出现时，
  说明 Prompt 或上下文截断出了问题。没有这个数字，这类退化只能靠人读答案
  发现。阶段 7 的 RAGAS faithfulness 会在此基础上做更严格的判定。
"""

from typing import Any

from shopkeeper_brain.orchestration.nodes.base import BaseNode
from shopkeeper_brain.orchestration.quality import answer_grounding_score
from shopkeeper_brain.orchestration.state import (
    STATUS_REFUSED,
    AgentRunContext,
    AgentState,
)
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class VerifyGroundingNode(BaseNode):
    """计算答案与上下文的重合度并记录告警。"""

    name = "verify_grounding"

    def run(self, state: AgentState, context: AgentRunContext) -> dict[str, Any]:
        """计算重合度。

        Args:
            state: 当前状态，读取 `answer_text`。
            context: 运行期上下文，读取 `rank.contexts` 与阈值。

        Returns:
            `grounding_score`。拒答时不做判断（拒答文案本身不含资料内容，
            重合度无意义），直接记为 1.0 表示「没有可幻觉的答案」。
        """
        answer_text = state.get("answer_text", "")
        rank = context.rank
        contexts = rank.contexts if rank is not None else ()

        if state.get("status") == STATUS_REFUSED:
            return {"grounding_score": 1.0}

        score = answer_grounding_score(answer_text, contexts)
        if score < context.grounding_min_overlap:
            logger.warning(
                "答案与上下文重合度偏低",
                grounding_score=score,
                threshold=context.grounding_min_overlap,
                answer_length=len(answer_text),
                contexts=len(contexts),
                trace_id=state.get("trace_id", ""),
            )
        return {"grounding_score": score}

    def describe_inputs(
        self,
        state: AgentState,
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输入摘要：答案长度与上下文条数。"""
        rank = context.rank
        return {
            "attempt": int(state.get("attempts", 0)),
            "answer_chars": len(state.get("answer_text", "")),
            "contexts": len(rank.contexts) if rank else 0,
        }
