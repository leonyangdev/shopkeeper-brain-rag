"""Agentic RAG 的图状态与运行期上下文。

职责：定义两张「状态表」——
1. `AgentState`：进入 Checkpointer 的图状态，只允许原始类型；
2. `AgentRunContext`：单次运行的重对象与依赖，由 `context_schema` 注入，
   不进入 Checkpointer。

在分层中的位置：编排层 `orchestration/`，只依赖 `core/`。

设计要点：
- **为什么状态里不放 `RetrievedChunk`**：`InMemorySaver` 用 pickle 序列化
  状态。把未注册的 dataclass 放进去会告警「反序列化未注册类型，未来版本
  将直接失败」；换成 Redis/Postgres 后端时这种状态根本无法持久化。
  因此「能进 Checkpointer 的只有可 JSON 化的东西」，重对象一律放
  `AgentRunContext`。
- **为什么 `node_log` 用归约器追加**：每个节点返回自己那一条轨迹，
  归约后自动形成按执行顺序排列的完整轨迹。若用「读旧列表再拼接」的写法，
  环里的并发/重入会丢日志。归约器同时做有界裁剪，防止带 Checkpointer 时
  轨迹跨轮无限累积。
- **为什么 `attempts` 放在状态里而不是运行期上下文**：路由函数只能读到
  状态。重试计数是路由的唯一依据，必须可被 Checkpointer 冻结 ——
  进程重启后「已经重试过几次」不能丢，否则会出现无限重试。
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.orchestration.contracts import (
    AgentServices,
    RankOutcome,
    RecallOutcome,
)
from shopkeeper_brain.orchestration.quality import ContextQualityEvaluator

# 状态里保留的轨迹条数上限。一条轨迹约几百字节，但带 Checkpointer 时
# `operator.add` 会跨轮累加 —— 不设上限的话，一场长对话的检查点会一直变胖，
# 换成持久化后端时就是持续的写放大。上限取「足够复盘一次重试」的量级。
MAX_NODE_LOG_ENTRIES = 60

# 图状态里的取值。用常量而不是裸字符串，避免「passed」写成「pass」后
# 路由静默走错分支 —— 这类错误不会有异常，只会让指标莫名其妙地变差。
STATUS_RUNNING = "running"
STATUS_RETRYING = "retrying"
STATUS_PASSED = "passed"
STATUS_REFUSED = "refused"
STATUS_ANSWERED = "answered"


def _append_bounded(
    left: list[dict[str, Any]] | None,
    right: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """合并轨迹并只保留最近的若干条。

    LangGraph 的归约器必须是纯函数，因此这里不读配置，上限用模块常量；
    轨迹是诊断信息不是业务数据，裁剪掉最旧的条目不会影响任何决策。
    """
    merged = [*(left or ()), *(right or ())]
    return merged[-MAX_NODE_LOG_ENTRIES:]


class AgentState(TypedDict, total=False):
    """图状态。

    所有字段都是原始类型或原始类型的容器，理由见模块 docstring。
    `total=False` 允许节点只返回自己改动的那几个键 —— LangGraph 按键合并，
    不必每个节点都回写整份状态。

    Args:
        question: 用户原始问题。
        trace_id: 追踪 ID，贯穿日志与前端。
        history: 多轮对话历史，形如 `[{"role": "user", "content": "..."}]`。
            由生成节点追加、按配置截断；追问解析与重试改写都要用它。
        retrieval_query: 实际送进召回的查询文本（可能是改写后的结果）。
        rewrite_applied: 本轮改写是否真正生效。
        rewrite_hyde_applied: 本轮 HyDE 是否真正生效。
        query_hint: 上一轮不合格的原因，作为重试改写的提示。
        attempts: 已执行的检索轮次，从 1 开始。重试次数 = attempts - 1。
        max_retry: 允许的最大重试次数。放进状态是为了让路由函数成为纯函数，
            单测不需要构造 Settings。
        quality_score: 上下文质量综合分。
        quality_reasons: 不达标原因列表，会拼成下一轮的 `query_hint`。
        quality_passed: 本轮质量是否达标。
        grounding_score: 答案与上下文的词项重合度，只用于诊断。
        status: 当前阶段状态，取值见本模块 `STATUS_*` 常量。
        answer_text: 最终答案正文（拒答时是拒答文案）。
        llm_calls: 本次问答累计的 LLM 调用次数，报告据此给出「自修正的代价」。
        refused: 是否走了拒答分支。
        node_log: 节点执行轨迹，每条形如
            `{"node": "retrieve", "attempt": 1, "elapsed_ms": 12.3,
            "inputs": {...}, "outputs": {...}}`。
    """

    question: str
    trace_id: str
    history: list[dict[str, str]]
    retrieval_query: str
    rewrite_applied: bool
    rewrite_hyde_applied: bool
    query_hint: str
    attempts: int
    max_retry: int
    quality_score: float
    quality_reasons: list[str]
    quality_passed: bool
    grounding_score: float
    status: str
    answer_text: str
    llm_calls: int
    refused: bool
    node_log: Annotated[list[dict[str, Any]], _append_bounded]


@dataclass
class AgentRunContext:
    """单次运行的依赖与重对象。

    为什么不进 Checkpointer：这里的字段（召回结果、上下文切片、答案对象、
    能力注入）要么是重对象，要么是进程内句柄，序列化没有意义。它们只活
    在本次 `graph.stream/invoke` 调用期间。

    Args:
        services: 能力注入点。生产环境是 `RAGPipeline`，测试里是假对象。
        quality: 上下文质量评估器。
        history_turns: 多轮历史保留的最大轮数（一轮 = 一问一答）。
        max_retry: 最大重试次数，建图时同时写进初始状态。
        grounding_min_overlap: 答案词项与上下文的最低重合度，低于它只记
            告警（见 `verify_grounding` 节点）。
        recall: 最近一轮召回结果，由 `recall` 节点写入。
        rank: 最近一轮排序结果，由 `fuse_and_rerank` 节点写入。
        answer: 最终答案对象，由生成或拒答节点写入。
    """

    services: AgentServices
    quality: ContextQualityEvaluator
    history_turns: int = 3
    max_retry: int = 2
    grounding_min_overlap: float = 0.3
    recall: RecallOutcome | None = None
    rank: RankOutcome | None = None
    answer: Answer | None = None
    log: list[dict[str, Any]] = field(default_factory=list)

    def append_turn(
        self,
        history: Sequence[dict[str, str]] | None,
        question: str,
        answer_text: str,
    ) -> list[dict[str, str]]:
        """把本轮的一问一答追加到历史，并按 `history_turns` 截断。

        为什么在节点里维护历史而不是让调用方拼：多轮记忆的价值在于
        「追问能用到上一轮的答案」。答案只有生成节点知道，让 API 层再拼
        一遍等于维护第二份事实来源。

        Args:
            history: 已有历史，允许为 None（新会话）。
            question: 本轮用户问题。
            answer_text: 本轮答案正文。

        Returns:
            截断后的历史列表。只保留最近若干轮 —— 追问只需要最近几轮，
            更早的内容对改写没有帮助，却会把 Prompt 撑长并抬高成本。
        """
        merged = [
            *list(history or ()),
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer_text},
        ]
        return self.trimmed_history(merged)

    def trimmed_history(
        self, history: Sequence[dict[str, str]] | None
    ) -> list[dict[str, str]]:
        """按轮数截断历史，保留最近的若干条消息。

        Args:
            history: 原始历史，允许为 None（新会话）。

        Returns:
            截断后的列表副本。
        """
        items = list(history or ())
        limit = self.history_turns * 2
        return items[-limit:] if limit > 0 else []
