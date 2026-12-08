"""答案生成节点（流式）。

职责：把上下文送进生成契约，边生成边把文本增量推给自定义流，最终把答案
对象写进运行期上下文、把正文与历史写进状态。

在分层中的位置：编排层 `orchestration/nodes/`。

设计要点：
- **为什么用 `get_stream_writer` 而不是让节点 yield**：LangGraph 的节点只能
  返回状态更新，不能直接向调用方吐数据。自定义流是把 token 传到
  `graph.stream(stream_mode="custom")` 的唯一通道。API 层据此保持原有的
  SSE 逐段下发，前端无感知。
- **为什么 LLM 调用次数在上下文里有答案时才 +1**：上下行为空时生成器
  直接拒答、不调用模型。若一律记 1，报告里的「平均 LLM 调用次数」会把
  拒答题的零成本也算成一次调用，自修正的代价被系统性高估。
"""

from typing import Any

from langgraph.config import get_stream_writer

from shopkeeper_brain.generation.generator import AnswerFinished, AnswerTextDelta
from shopkeeper_brain.orchestration.nodes.base import BaseNode
from shopkeeper_brain.orchestration.state import (
    STATUS_ANSWERED,
    STATUS_REFUSED,
    AgentRunContext,
    AgentState,
)

# 自定义流的事件名。API 层与图之间只靠这个字符串约定，避免把
# UI 协议细节泄漏进节点。
ANSWER_DELTA_EVENT = "answer_delta"


class GenerateNode(BaseNode):
    """流式生成答案。"""

    name = "generate"

    def run(self, state: AgentState, context: AgentRunContext) -> dict[str, Any]:
        """调用生成契约并把增量推给自定义流。

        Args:
            state: 当前状态，读取 `question` / `trace_id` / `history`。
            context: 运行期上下文，读取 `rank.contexts`，写入 `answer`。

        Returns:
            `answer_text`、`status`、累计 `llm_calls` 与截断后的 `history`。
        """
        writer = get_stream_writer()
        rank = context.rank
        contexts = rank.contexts if rank is not None else ()
        question = state.get("question", "")
        trace_id = state.get("trace_id", "")

        for event in context.services.stream_generate(
            question,
            contexts,
            trace_id=trace_id,
        ):
            if isinstance(event, AnswerTextDelta):
                writer({"type": ANSWER_DELTA_EVENT, "text": event.text})
            elif isinstance(event, AnswerFinished):
                context.answer = event.answer

        answer_text = context.answer.text if context.answer is not None else ""
        # 生成器自身也可能判定资料不足而拒答（模型输出拒答标记）。
        # 那种情况下状态必须是 refused，否则报告会把拒答算成「有答案」。
        refused = bool(context.answer is not None and context.answer.is_refused)
        return {
            "answer_text": answer_text,
            "status": STATUS_REFUSED if refused else STATUS_ANSWERED,
            "refused": refused,
            "llm_calls": int(state.get("llm_calls", 0)) + (1 if contexts else 0),
            "history": context.append_turn(state.get("history"), question, answer_text),
        }

    def describe_inputs(
        self,
        state: AgentState,
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输入摘要：上下文条数与总字符数（Prompt 长度的近似）。"""
        rank = context.rank
        contexts = rank.contexts if rank is not None else ()
        return {
            "attempt": int(state.get("attempts", 0)),
            "contexts": len(contexts),
            "context_chars": sum(len(chunk.text) for chunk in contexts),
        }

    def describe_outputs(
        self,
        update: dict[str, Any],
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """输出摘要：答案长度、引用数、是否为拒答。"""
        answer = context.answer
        return {
            "answer_chars": len(str(update.get("answer_text", ""))),
            "citations": len(answer.citations) if answer else 0,
            "refused": update.get("refused"),
            "llm_calls": update.get("llm_calls"),
        }
