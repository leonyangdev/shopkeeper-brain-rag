"""拒答节点。

职责：重试预算耗尽仍不达标时，产出一条明确的拒答答案。

在分层中的位置：编排层 `orchestration/nodes/`。

设计要点：
- **为什么拒答不调用 LLM**：此时已经确定「资料不足」，再让模型解释一遍只会
  增加一次调用与一次幻觉机会。文案固定、原因结构化，前端与评测都能稳定识别
  （`AnswerStatus.REFUSED`）。
- **为什么把检索失败原因写进 `refused_reason`**：拒答有两种截然不同的原因 ——
  「知识库里确实没有」与「有但没检索到」。前者是对的，后者是缺陷。
  把质量评估的原因落进拒答字段，才能按原因统计并定位召回问题。
"""

from typing import Any

from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.core.enums import AnswerStatus
from shopkeeper_brain.generation.prompts import REFUSAL_ANSWER
from shopkeeper_brain.orchestration.nodes.base import BaseNode
from shopkeeper_brain.orchestration.state import (
    STATUS_REFUSED,
    AgentRunContext,
    AgentState,
)
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class RefuseNode(BaseNode):
    """生成确定性拒答。"""

    name = "refuse"

    def run(self, state: AgentState, context: AgentRunContext) -> dict[str, Any]:
        """构造拒答答案并落进状态。

        Args:
            state: 当前状态，读取 `quality_reasons` / `attempts` / `trace_id`。
            context: 运行期上下文，写入 `answer`（供调用方取引用与状态）。

        Returns:
            `answer_text` / `status` / `refused` / 追加历史后的 `history`。
        """
        reasons = state.get("quality_reasons") or ["上下文质量不足"]
        reason = (
            f"检索 {int(state.get('attempts', 0))} 轮后上下文仍不满足质量要求："
            + "；".join(str(item) for item in reasons)
        )
        answer = Answer(
            text=REFUSAL_ANSWER,
            status=AnswerStatus.REFUSED,
            refused_reason=reason,
            trace_id=state.get("trace_id", ""),
        )
        context.answer = answer
        logger.info(
            "自修正重试耗尽，拒答",
            attempts=int(state.get("attempts", 0)),
            max_retry=int(state.get("max_retry", 0)),
            reasons=list(reasons),
            trace_id=state.get("trace_id", ""),
        )
        return {
            "answer_text": answer.text,
            "status": STATUS_REFUSED,
            "refused": True,
            "history": context.append_turn(
                state.get("history"),
                state.get("question", ""),
                answer.text,
            ),
        }

    def describe_inputs(
        self,
        state: AgentState,
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输入摘要：已用轮次与失败原因。"""
        return {
            "attempts": int(state.get("attempts", 0)),
            "max_retry": int(state.get("max_retry", 0)),
            "quality_reasons": state.get("quality_reasons") or [],
        }
