"""Agentic RAG（阶段 6）的单元测试。

覆盖验收要求的三件事：条件路由、重试计数、终止条件；另外验证
「关闭开关后行为与阶段 5 一致」以及「Checkpointer 让多轮用到上文」。

为什么用假服务而不是真实检索组件：这一段逻辑的核心是「什么时候重试、
什么时候停」而不是「召回准不准」。用假服务能把重试次数断言成精确整数，
不依赖 Milvus 与 LLM 的可用性，跑一次不到一秒。
"""

from collections.abc import Iterator, Sequence

import pytest

from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.agentic import AgenticConfig
from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import AnswerStatus, RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.generation.generator import AnswerFinished, AnswerTextDelta
from shopkeeper_brain.knowledge_graph.augmenter import NoopGraphAugmenter
from shopkeeper_brain.orchestration.builder import build_rag_graph, initial_state
from shopkeeper_brain.orchestration.contracts import (
    RankOutcome,
    RecallOutcome,
    RewriteOutcome,
)
from shopkeeper_brain.orchestration.edges import (
    NODE_GENERATE,
    NODE_REFUSE,
    NODE_REWRITE,
    route_after_evaluation,
)
from shopkeeper_brain.orchestration.memory import reset_checkpointer
from shopkeeper_brain.orchestration.quality import (
    ContextQualityEvaluator,
    answer_grounding_score,
    query_terms,
)
from shopkeeper_brain.orchestration.state import AgentRunContext, AgentState
from shopkeeper_brain.pipeline.rag import (
    QueryUnderstood,
    RAGPipeline,
    RetrievalCompleted,
)
from shopkeeper_brain.query.base import BaseQueryRewriter
from shopkeeper_brain.retrieval.base import BaseRetriever

QUALITY = ContextQualityEvaluator(threshold=0.6, min_strength=0.35, min_coverage=0.3)


def make_chunk(text: str, score: float = 0.9) -> RetrievedChunk:
    """构造一条上下文切片。"""
    return RetrievedChunk(
        chunk_id=f"c{abs(hash(text)) % 10000}",
        text=text,
        score=score,
        source=RecallSource.DENSE,
        metadata=ChunkMetadata(
            chunk_id="c1",
            doc_id="doc-1",
            chunk_index=0,
            file_name="manual.pdf",
            page_no=1,
        ),
        rank=1,
    )


# ────────────────────────── 路由 ──────────────────────────


def test_route_passes_to_generate_when_quality_ok() -> None:
    """质量达标直接生成，不消耗任何重试预算。"""
    state: AgentState = {"quality_passed": True, "attempts": 1, "max_retry": 2}
    assert route_after_evaluation(state) == NODE_GENERATE


def test_route_retries_while_budget_remains() -> None:
    """不合格且还有预算时回到改写。"""
    state: AgentState = {"quality_passed": False, "attempts": 1, "max_retry": 2}
    assert route_after_evaluation(state) == NODE_REWRITE


def test_route_refuses_after_retry_budget_exhausted() -> None:
    """第 3 轮仍不合格必拒答：max_retry=2 表示最多重试两次。"""
    state: AgentState = {"quality_passed": False, "attempts": 3, "max_retry": 2}
    assert route_after_evaluation(state) == NODE_REFUSE


def test_route_refuses_immediately_when_retry_disabled() -> None:
    """max_retry=0 时首轮不合格就直接拒答，不会进入环。"""
    state: AgentState = {"quality_passed": False, "attempts": 1, "max_retry": 0}
    assert route_after_evaluation(state) == NODE_REFUSE


# ────────────────────────── 质量评估 ──────────────────────────


def test_quality_rejects_empty_contexts() -> None:
    """没有上下文就没有可评估对象，必须判为不达标。"""
    result = QUALITY.evaluate("G540 加内存", (), rerank_applied=True)
    assert result.passed is False
    assert result.score == 0.0
    assert result.reasons


def test_quality_ignores_rerank_score_when_rerank_disabled() -> None:
    """关闭精排时分数是 RRF 量纲，不能当 0~1 置信度使用。"""
    contexts = (make_chunk("G540 内存安装步骤", score=0.02),)
    result = QUALITY.evaluate("G540 内存", contexts, rerank_applied=False)

    assert result.strength is None
    assert result.passed is True


def test_quality_fails_when_query_terms_missing() -> None:
    """上下文里完全没有问题中的型号时，即使精排分数高也要重试。"""
    contexts = (make_chunk("UT196 量程选择说明", score=0.95),)
    result = QUALITY.evaluate("G540 内存", contexts, rerank_applied=True)

    assert result.passed is False
    assert any("覆盖率" in reason for reason in result.reasons)


def test_query_terms_keeps_models_and_chinese_bigrams() -> None:
    """型号与中文二元组都要保留：前者靠稀疏召回精确匹配，后者是中文分词底线。"""
    terms = query_terms("G540 怎么加内存")
    assert "g540" in terms
    assert "内存" in terms


def test_grounding_score_detects_unrelated_answer() -> None:
    """答案与上下文完全不重合时分数接近 0，可用于发现幻觉。"""
    contexts = (make_chunk("G540 内存安装步骤", score=0.9),)
    assert answer_grounding_score("完全无关的结论", contexts) < 0.2


# ────────────────────────── 图执行 ──────────────────────────


class FakeServices:
    """按轮次决定上下文质量的假服务。"""

    def __init__(
        self, *, failing_rounds: int, question_terms: str = "G540 内存"
    ) -> None:
        self.failing_rounds = failing_rounds
        self.question_terms = question_terms
        self.rewrite_calls: list[tuple[int, str, int]] = []
        self.histories: list[Sequence[dict[str, str]]] = []
        self.generate_calls = 0

    def rewrite(
        self,
        question: str,
        *,
        history: Sequence[dict[str, str]] = (),
        hint: str = "",
        attempt: int = 1,
    ) -> RewriteOutcome:
        self.rewrite_calls.append((attempt, hint, len(history)))
        self.histories.append(list(history))
        return RewriteOutcome(
            query=f"{question}#{attempt}",
            applied_rewrite=True,
            llm_calls=1,
            basis="retry" if attempt > 1 else "initial",
        )

    def recall(self, question: str, retrieval_query: str) -> RecallOutcome:
        return RecallOutcome(
            results={RecallSource.DENSE: (make_chunk("召回占位"),)},
            per_source_elapsed=((RecallSource.DENSE, 1.0),),
            elapsed_ms=1.0,
        )

    def rank(self, question: str, recall: RecallOutcome) -> RankOutcome:
        round_index = len(self.rewrite_calls)
        if round_index <= self.failing_rounds:
            contexts = (make_chunk("与本问题无关的段落", score=0.1),)
        else:
            contexts = (make_chunk(f"{self.question_terms} 的安装步骤", score=0.9),)
        return RankOutcome(
            contexts=contexts,
            ordered=contexts,
            fused=contexts,
            rerank_applied=True,
        )

    def stream_generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        *,
        trace_id: str = "",
    ) -> Iterator[AnswerTextDelta | AnswerFinished]:
        self.generate_calls += 1
        yield AnswerTextDelta("答案")
        yield AnswerFinished(Answer(text="答案 [1]", trace_id=trace_id))


def _run_graph(
    services: FakeServices,
    *,
    max_retry: int = 2,
    answer_enabled: bool = True,
    thread_id: str = "",
    checkpointer=None,
) -> dict:
    """跑一次图并返回合并后的状态。

    合并的是各节点的状态增量，不是图最终的完整状态：`stream_mode="updates"`
    给的是每个节点自己返回的那份增量，归约（如 `node_log` 的追加）发生在图
    内部。轨迹因此单独从 `context.log` 取，那才是按执行顺序的完整记录。
    """
    graph = build_rag_graph(
        services=services,
        quality=QUALITY,
        max_retry=max_retry,
        history_turns=3,
        grounding_min_overlap=0.3,
        answer_enabled=answer_enabled,
        checkpointer=checkpointer,
    )
    context = AgentRunContext(services=services, quality=QUALITY, max_retry=max_retry)
    merged: dict = {}
    for update in graph.stream(
        initial_state(question="G540 内存怎么装", trace_id="t-1", max_retry=max_retry),
        {"configurable": {"thread_id": thread_id or "ephemeral"}},
        context=context,
        stream_mode="updates",
    ):
        for payload in update.values():
            merged.update(payload or {})
    merged["answer"] = context.answer
    merged["node_log"] = context.log
    return merged


def test_graph_retries_exactly_max_retry_times_then_refuses() -> None:
    """首次检索必然失败时，重试次数必须正好等于 max_retry，然后拒答。"""
    services = FakeServices(failing_rounds=99)
    state = _run_graph(services, max_retry=2)

    assert state["attempts"] == 3  # 首轮 + 2 次重试
    assert len(services.rewrite_calls) == 3
    assert state["refused"] is True
    assert state["status"] == "refused"
    # 拒答不调用 LLM：改写 3 次 = 3 次调用，生成节点一次都没跑
    assert services.generate_calls == 0
    assert state["llm_calls"] == 3


def test_graph_stops_retrying_once_quality_passes() -> None:
    """第二轮达标后不再重试，行为与终止条件一致。"""
    services = FakeServices(failing_rounds=1)
    state = _run_graph(services, max_retry=2)

    assert state["attempts"] == 2
    assert len(services.rewrite_calls) == 2
    assert state["quality_passed"] is True
    assert state["refused"] is False
    assert services.generate_calls == 1


def test_graph_passes_hint_to_next_rewrite() -> None:
    """重试改写必须拿到上一轮失败原因，否则等于把同一查询再检索一遍。"""
    services = FakeServices(failing_rounds=1)
    _run_graph(services, max_retry=2)

    first_attempt, first_hint, _ = services.rewrite_calls[0]
    second_attempt, second_hint, _ = services.rewrite_calls[1]
    assert (first_attempt, first_hint) == (1, "")
    assert second_attempt == 2
    assert "覆盖率" in second_hint


def test_graph_records_node_log_for_every_node() -> None:
    """每个节点都要留下可追踪的输入输出，验收要求逐节点可观测。"""
    services = FakeServices(failing_rounds=1)
    state = _run_graph(services, max_retry=2)

    nodes = [entry["node"] for entry in state["node_log"]]
    assert nodes[:3] == ["rewrite", "retrieve", "fuse_and_rerank"]
    assert "evaluate_context" in nodes
    assert "generate" in nodes
    assert "verify_grounding" in nodes
    assert all("inputs" in entry and "outputs" in entry for entry in state["node_log"])


def test_retrieval_only_graph_never_generates() -> None:
    """评测检索指标时不能顺带调用生成模型。"""
    services = FakeServices(failing_rounds=0)
    state = _run_graph(services, answer_enabled=False)

    assert services.generate_calls == 0
    assert state["quality_passed"] is True


def test_checkpointer_restores_history_across_turns() -> None:
    """同一个 thread_id 的第二轮必须能看到上一轮的一问一答。"""
    reset_checkpointer()
    from shopkeeper_brain.orchestration.memory import get_checkpointer

    checkpointer = get_checkpointer()
    services = FakeServices(failing_rounds=0)
    _run_graph(services, thread_id="thread-1", checkpointer=checkpointer)
    _run_graph(services, thread_id="thread-1", checkpointer=checkpointer)

    first_history, second_history = services.histories[0], services.histories[1]
    assert list(first_history) == []
    assert [item["role"] for item in second_history] == ["user", "assistant"]
    assert second_history[-1]["content"] == "答案 [1]"
    # 轮次必须按请求重置，否则第二轮的重试预算会被上一轮用光
    assert [call[0] for call in services.rewrite_calls] == [1, 1]
    reset_checkpointer()


def test_isolated_threads_do_not_share_history() -> None:
    """不同会话之间不能串历史。"""
    reset_checkpointer()
    from shopkeeper_brain.orchestration.memory import get_checkpointer

    checkpointer = get_checkpointer()
    services = FakeServices(failing_rounds=0)
    _run_graph(services, thread_id="thread-a", checkpointer=checkpointer)
    _run_graph(services, thread_id="thread-b", checkpointer=checkpointer)

    assert list(services.histories[1]) == []
    reset_checkpointer()


# ────────────────────────── 流水线接线 ──────────────────────────


class CountingRewriter(BaseQueryRewriter):
    """记录调用次数的改写替身。"""

    def __init__(self) -> None:
        self.calls = 0
        self.hints: list[str] = []

    def rewrite(self, question: str) -> str:
        self.calls += 1
        return f"{question} 改写"

    def rewrite_with_context(
        self,
        question: str,
        *,
        history: Sequence[dict[str, str]] = (),
        hint: str = "",
    ) -> str:
        self.calls += 1
        self.hints.append(hint)
        return f"{question} 改写{self.calls}"


class FixedRetriever(BaseRetriever):
    """始终返回同一段文本的召回替身。"""

    def __init__(self, text: str) -> None:
        self._text = text
        self.calls = 0

    @property
    def source(self) -> RecallSource:
        return RecallSource.DENSE

    def retrieve(
        self,
        query: str,
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
    ) -> list[RetrievedChunk]:
        self.calls += 1
        return [make_chunk(self._text)]


class FixedGenerator:
    """固定答案的生成器替身。"""

    def __init__(self) -> None:
        self.calls = 0

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        *,
        trace_id: str = "",
    ) -> Answer:
        self.calls += 1
        return Answer(text="答案 [1]", trace_id=trace_id)

    def stream_generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        *,
        trace_id: str = "",
    ) -> Iterator[AnswerTextDelta | AnswerFinished]:
        self.calls += 1
        yield AnswerTextDelta("答案")
        yield AnswerFinished(Answer(text="答案 [1]", trace_id=trace_id))


def _build_pipeline(
    *,
    self_correction: bool,
    retriever_text: str = "G540 内存安装步骤",
    max_retry: int = 2,
) -> tuple[RAGPipeline, CountingRewriter, FixedGenerator, FixedRetriever]:
    rewriter = CountingRewriter()
    generator = FixedGenerator()
    retriever = FixedRetriever(retriever_text)
    pipeline = RAGPipeline(
        retrievers={RecallSource.DENSE: retriever},
        ablation=AblationConfig(
            enable_dense_recall=True,
            enable_sparse_recall=False,
            enable_fusion=False,
            enable_rerank=False,
            enable_query_rewrite=True,
            enable_self_correction=self_correction,
        ),
        augmenter=NoopGraphAugmenter(),
        generator=generator,
        query_rewriter=rewriter,
        top_k_by_source={RecallSource.DENSE: 1},
        context_top_k=1,
        agentic=AgenticConfig(
            max_retry=max_retry,
            context_quality_threshold=0.6,
            context_quality_min_coverage=0.3,
        ),
    )
    return pipeline, rewriter, generator, retriever


def test_self_correction_off_keeps_straight_line_behaviour() -> None:
    """关闭开关时行为与阶段 5 一致：单轮改写、不重试、不建图。"""
    pipeline, rewriter, _, retriever = _build_pipeline(self_correction=False)
    state = pipeline.retrieve("G540 内存怎么装", trace_id="t-1")

    assert state.attempts == 1
    assert state.refused is False
    assert rewriter.calls == 1
    assert retriever.calls == 1
    assert pipeline._graph is None


def test_self_correction_on_retries_until_quality_passes() -> None:
    """开关打开后，首轮上下文不相关会触发重试，日志中可见多轮事件。"""
    pipeline, rewriter, generator, retriever = _build_pipeline(
        self_correction=True,
        retriever_text="与本问题无关的段落",
        max_retry=2,
    )
    events = list(pipeline.stream_retrieve("G540 内存怎么装", trace_id="t-1"))

    assert sum(isinstance(event, QueryUnderstood) for event in events) == 3
    assert rewriter.calls == 3
    assert retriever.calls == 3
    state = events[-1].state
    assert isinstance(events[-1], RetrievalCompleted)
    assert state.refused is True
    assert state.attempts == 3
    assert state.llm_calls == 3
    assert generator.calls == 0


def test_self_correction_answers_when_context_recovers() -> None:
    """达标后走生成，且答案与检索状态一起返回。"""

    class RecoveringRetriever(FixedRetriever):
        """第一轮返回无关内容，之后返回正确内容。"""

        def retrieve(self, query, top_k, *, tenant_id=None, expr=None):
            self.calls += 1
            text = "无关段落" if self.calls == 1 else "G540 内存安装步骤"
            from dataclasses import replace as dataclass_replace

            return [
                dataclass_replace(
                    make_chunk(text), score=0.2 if self.calls == 1 else 0.9
                )
            ]

    rewriter = CountingRewriter()
    generator = FixedGenerator()
    retriever = RecoveringRetriever("占位")
    pipeline = RAGPipeline(
        retrievers={RecallSource.DENSE: retriever},
        ablation=AblationConfig(
            enable_dense_recall=True,
            enable_sparse_recall=False,
            enable_fusion=False,
            enable_rerank=False,
            enable_query_rewrite=True,
            enable_self_correction=True,
        ),
        augmenter=NoopGraphAugmenter(),
        generator=generator,
        query_rewriter=rewriter,
        top_k_by_source={RecallSource.DENSE: 1},
        context_top_k=1,
        agentic=AgenticConfig(max_retry=2, context_quality_min_coverage=0.3),
    )
    state = pipeline.ask("G540 内存怎么装", trace_id="t-1")

    assert state.attempts == 2
    assert state.refused is False
    assert state.answer is not None
    assert state.answer.text == "答案 [1]"
    assert generator.calls == 1


@pytest.mark.parametrize("max_retry", [0, 1, 2])
def test_retry_count_never_exceeds_configuration(max_retry: int) -> None:
    """不同配置下重试次数都精确等于 max_retry，既不少也不多。"""
    services = FakeServices(failing_rounds=99)
    state = _run_graph(services, max_retry=max_retry)

    assert state["attempts"] == max_retry + 1
    assert len(services.rewrite_calls) == max_retry + 1
    assert state["refused"] is True
    assert state["answer"].status is AnswerStatus.REFUSED
