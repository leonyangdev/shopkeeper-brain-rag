"""组装 Agentic RAG 状态图。

职责：把七个节点按「直线 + 一个环」连起来并编译，图结构只在这里定义一次。

在分层中的位置：编排层 `orchestration/`。它只 import 节点、路由与契约，
不 import `pipeline/`，因此能力如何实现与图结构完全解耦 ——
单测可以用假服务把图跑通，生产用 `RAGPipeline` 注入。

设计要点：
- **环的位置**：`evaluate_context` → `rewrite` 是唯一回边。回到 `rewrite`
  而不是回到 `retrieve`，是因为「重试相同的查询得到相同结果」——
  不改查询的机械重试只会浪费延迟，这是自修正能不能真的带来收益的关键。
- **为什么提供 `answer_enabled=False`**：评测检索指标时只需要
  `rewrite → retrieve → fuse_and_rerank → evaluate_context`，
  跑生成会额外消耗 LLM 额度并让延迟口径失真。同一张图复用，
  避免「评测版」与「生产版」两套实现慢慢分叉。
- **为什么 Checkpointer 由调用方决定**：评测、单元测试不需要会话记忆，
  传入 `None` 就走无状态编译。把「要不要记忆」变成参数而不是全局开关，
  才能在不改图的前提下分别测量「有无记忆」。
"""

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from shopkeeper_brain.orchestration.contracts import AgentServices
from shopkeeper_brain.orchestration.edges import (
    NODE_GENERATE,
    NODE_REFUSE,
    NODE_REWRITE,
    route_after_evaluation,
)
from shopkeeper_brain.orchestration.nodes.evaluate_context import EvaluateContextNode
from shopkeeper_brain.orchestration.nodes.fuse_and_rerank import FuseAndRerankNode
from shopkeeper_brain.orchestration.nodes.generate import GenerateNode
from shopkeeper_brain.orchestration.nodes.refuse import RefuseNode
from shopkeeper_brain.orchestration.nodes.retrieve import RetrieveNode
from shopkeeper_brain.orchestration.nodes.rewrite import RewriteNode
from shopkeeper_brain.orchestration.nodes.verify_grounding import VerifyGroundingNode
from shopkeeper_brain.orchestration.quality import ContextQualityEvaluator
from shopkeeper_brain.orchestration.state import AgentRunContext, AgentState

# 节点名。外部（pipeline 的事件翻译、评测脚本的阶段识别）需要按名字判断
# 「哪个节点完成了」，因此集中定义，避免字符串各写一遍写错。
NODE_RETRIEVE = "retrieve"
NODE_FUSE_AND_RERANK = "fuse_and_rerank"
NODE_EVALUATE_CONTEXT = "evaluate_context"
NODE_VERIFY_GROUNDING = "verify_grounding"


def build_rag_graph(
    *,
    services: AgentServices,
    quality: ContextQualityEvaluator,
    max_retry: int,
    history_turns: int,
    grounding_min_overlap: float,
    answer_enabled: bool = True,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph:
    """构建并编译问答状态图。

    Args:
        services: 能力注入点（生产环境是 `RAGPipeline`）。
        quality: 上下文质量评估器。
        max_retry: 最大重试次数。同时写入每次运行的初始状态，供路由读取。
        history_turns: 多轮历史保留的轮数。
        grounding_min_overlap: 答案落地校验的最低重合度。
        answer_enabled: 是否包含生成与落地校验节点。评测检索指标时置 False。
        checkpointer: 会话检查点。为 None 时不启用多轮记忆。

    Returns:
        已编译的图。调用方用 `stream` / `invoke` 执行，
        并通过 `context=` 传入 `AgentRunContext`。
    """
    builder: StateGraph = StateGraph(AgentState, context_schema=AgentRunContext)

    builder.add_node(NODE_REWRITE, RewriteNode())
    builder.add_node(NODE_RETRIEVE, RetrieveNode())
    builder.add_node(NODE_FUSE_AND_RERANK, FuseAndRerankNode())
    builder.add_node(NODE_EVALUATE_CONTEXT, EvaluateContextNode())
    builder.add_node(NODE_REFUSE, RefuseNode())
    if answer_enabled:
        builder.add_node(NODE_GENERATE, GenerateNode())
        builder.add_node(NODE_VERIFY_GROUNDING, VerifyGroundingNode())

    builder.add_edge(START, NODE_REWRITE)
    builder.add_edge(NODE_REWRITE, NODE_RETRIEVE)
    builder.add_edge(NODE_RETRIEVE, NODE_FUSE_AND_RERANK)
    builder.add_edge(NODE_FUSE_AND_RERANK, NODE_EVALUATE_CONTEXT)

    # 达标后：有生成节点就生成并校验，没有就直接结束（评测检索用）。
    paths: dict[str, str] = {
        NODE_REWRITE: NODE_REWRITE,
        NODE_REFUSE: NODE_REFUSE,
    }
    if answer_enabled:
        paths[NODE_GENERATE] = NODE_GENERATE
        builder.add_edge(NODE_GENERATE, NODE_VERIFY_GROUNDING)
        builder.add_edge(NODE_VERIFY_GROUNDING, END)
    else:
        paths[NODE_GENERATE] = END

    builder.add_conditional_edges(
        NODE_EVALUATE_CONTEXT,
        route_after_evaluation,
        paths,
    )
    builder.add_edge(NODE_REFUSE, END)

    return builder.compile(checkpointer=checkpointer)


def initial_state(
    *,
    question: str,
    trace_id: str,
    max_retry: int,
) -> AgentState:
    """构造一次运行的初始状态。

    为什么显式重置全部计数字段：图带 Checkpointer 时，输入会与上一轮的
    状态合并。若不重置 `attempts` / `quality_passed` / `node_log` 等字段，
    第二轮的轮次会从上一次的 3 开始，重试预算直接被耗光。
    `history` 故意不重置 —— 它正是多轮记忆要保留的部分。

    Args:
        question: 用户原始问题。
        trace_id: 追踪 ID。
        max_retry: 本次运行的重试上限。

    Returns:
        可直接作为 `graph.stream` 输入的字典。
    """
    return {
        "question": question,
        "trace_id": trace_id,
        "retrieval_query": "",
        "rewrite_applied": False,
        "rewrite_hyde_applied": False,
        "query_hint": "",
        "attempts": 0,
        "max_retry": max_retry,
        "quality_score": 0.0,
        "quality_reasons": [],
        "quality_passed": False,
        "grounding_score": 0.0,
        "status": "running",
        "answer_text": "",
        "llm_calls": 0,
        "refused": False,
        # node_log 有 operator.add 归约器，显式清空本轮轨迹。
        "node_log": [],
    }
