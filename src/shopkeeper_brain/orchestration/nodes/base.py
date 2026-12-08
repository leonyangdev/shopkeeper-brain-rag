"""节点基类：统一「输入 → 输出 + 耗时」的轨迹记录。

职责：把每个节点都会做的三件事收拢到一处 —— 计时、记录输入输出摘要、
把轨迹写进状态与日志。

在分层中的位置：编排层 `orchestration/nodes/` 的内部基础设施。

设计要点：
- **为什么轨迹要同时进状态和日志**：日志给人排查（带 trace_id 可全文检索），
  状态给程序消费（评测报告要统计「每轮召回了多少条」「重试了几次」）。
  只写日志就无法出报告，只写状态就难以定位线上偶发问题。
- **为什么摘要里只放计数与短文本**：节点轨迹会进入 Checkpointer 的
  `node_log`。放整段上下文会让状态膨胀，而且上下文内容在 `AgentRunContext`
  里已经有完整副本，轨迹只需要「够读懂流程」的摘要。
"""

from time import perf_counter
from typing import Any

from langgraph.runtime import Runtime

from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.orchestration.state import AgentRunContext, AgentState
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class BaseNode:
    """图节点的公共骨架。

    子类只需实现 `run`（纯业务），并在 `describe_inputs` / `describe_outputs`
    里决定轨迹里要暴露哪些摘要。
    """

    name: str = ""

    def __call__(
        self,
        state: AgentState,
        runtime: Runtime[AgentRunContext],
    ) -> dict[str, Any]:
        """执行节点并记录轨迹。

        Args:
            state: 当前图状态（只读，修改通过返回值）。
            runtime: LangGraph 运行时，`context` 是本次运行的
                `AgentRunContext`。

        Returns:
            状态的增量更新。除业务字段外固定包含一条 `node_log`。

        Raises:
            ShopkeeperBrainError: 业务异常原样抛出。图会中断，由调用方
                决定如何呈现 —— 在节点里吞掉异常会让「检索失败」伪装成
                「检索到空结果」，进而触发无意义的重试。
        """
        context = runtime.context
        attempt = int(state.get("attempts", 0))
        inputs = self.describe_inputs(state, context)
        started = perf_counter()
        try:
            update = self.run(state, context)
        except ShopkeeperBrainError as error:
            logger.warning(
                "Agent 节点失败",
                node=self.name,
                attempt=attempt,
                elapsed_ms=round((perf_counter() - started) * 1000, 1),
                inputs=inputs,
                error=str(error),
                trace_id=state.get("trace_id", ""),
            )
            raise

        elapsed_ms = round((perf_counter() - started) * 1000, 1)
        outputs = self.describe_outputs(update, context)
        entry = {
            "node": self.name,
            "attempt": attempt,
            "elapsed_ms": elapsed_ms,
            "inputs": inputs,
            "outputs": outputs,
        }
        logger.info(
            "Agent 节点完成",
            node=self.name,
            attempt=attempt,
            elapsed_ms=elapsed_ms,
            inputs=inputs,
            outputs=outputs,
            trace_id=state.get("trace_id", ""),
        )
        context.log.append(entry)
        return {**update, "node_log": [entry]}

    def run(self, state: AgentState, context: AgentRunContext) -> dict[str, Any]:
        """节点业务逻辑。

        Args:
            state: 当前图状态。
            context: 运行期上下文，重对象从这里读写。

        Returns:
            状态的增量更新。
        """
        raise NotImplementedError

    def describe_inputs(
        self,
        state: AgentState,
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """节点输入的摘要，默认只给轮次与查询。"""
        return {
            "attempt": int(state.get("attempts", 0)),
            "query": state.get("retrieval_query") or state.get("question", ""),
        }

    def describe_outputs(
        self,
        update: dict[str, Any],
        context: AgentRunContext,
    ) -> dict[str, Any]:
        """节点输出的摘要，默认回显全部标量字段。

        默认实现会跳过 `node_log`（它本身是轨迹）与容器字段（召回结果、
        上下文这类重对象不进状态，需要摘要的节点自行覆写本方法）。
        """
        return {
            key: value
            for key, value in update.items()
            if key != "node_log" and not isinstance(value, (list, dict))
        }
