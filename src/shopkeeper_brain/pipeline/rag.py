"""检索生成流水线（直线版）。

职责：串联「召回 → 上下文截断 → 图谱增强 → 生成」四个步骤，
把一次问答的中间状态与最终答案整理成 `RAGState`。

在分层中的位置：编排层 pipeline。只依赖能力层抽象（`BaseRetriever`、
`BaseLLM`、`GraphAugmenter`）与领域模型，具体实现由脚本入口注入。

设计要点：
- **为什么阶段 2 就用直线函数而不是 LangGraph**：当前流程没有环，
  图结构只会增加一层阅读成本。真正需要图的是阶段 6 的「上下文质量不达标
  就回到改写重试」，到那时再引入才是「因为需要」。
- **为什么开关判断只出现在这里**：`AblationConfig` 是编排层的输入。
  召回实现、生成实现都不知道自己是否被启用，因此每个能力都能独立测试，
  新增一项技术也只需在这里多注册一路、多一个开关。
- **为什么检索与生成拆成两个方法**：评测只需要检索，不应为了跑 Recall
  去构造 LLM 客户端或消耗 API 额度。`retrieve` 可独立使用，
  `ask` 才要求注入生成器。
- **为什么图谱增强失败只降级不报错**：图谱是「增强」而非「依赖」。
  Neo4j 故障时仍应能用向量召回作答，否则可用性会被一个可选组件拖垮。
"""

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from time import perf_counter

from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.evidence import EvidenceBudget, EvidenceHop, evidence_hops
from shopkeeper_brain.core.retrieval import GraphPath, RetrievedChunk
from shopkeeper_brain.exceptions import ConfigError, ShopkeeperBrainError
from shopkeeper_brain.generation.generator import (
    AnswerFinished,
    AnswerGenerator,
    AnswerTextDelta,
)
from shopkeeper_brain.knowledge_graph.augmenter import GraphAugmenter
from shopkeeper_brain.pipeline.evidence import (
    bridge_query,
    complete_context,
    graph_score_fusion,
    hop_aware_order,
    merge_candidates,
    missing_hops,
    scoring_chunks,
)
from shopkeeper_brain.query.base import (
    BaseHypotheticalDocumentGenerator,
    BaseQueryRewriter,
)
from shopkeeper_brain.rerank.base import BaseReranker
from shopkeeper_brain.retrieval.base import BaseRetriever
from shopkeeper_brain.retrieval.fusion.base import BaseFusion
from shopkeeper_brain.retrieval.registry import RetrieverRegistry
from shopkeeper_brain.utils.logging import get_logger, get_trace_id

logger = get_logger(__name__)


@dataclass(frozen=True)
class RAGState:
    """一次问答的完整中间状态。

    阶段 6 会把「各节点输入输出」建模成正式的图状态；这里先用最小的
    不可变快照满足阶段 2 的需求，并提前把 `graph_context` 字段留好。

    Args:
        trace_id: 贯穿整条链路的追踪 ID。
        question: 用户原始问题。
        recall_results: 各召回来源的原始结果。保留分路结果而不是只留合并后
            列表，是因为调试与评测需要知道「这条来自稠密还是稀疏」。
        ranked_chunk_ids: 按最终排序（阶段 2 即召回顺序）的全部候选 ID，
            未做 Prompt 截断。评测需要看前 10/20 名，不能只拿截断后的上下文。
        contexts: 截断、增强之后真正送进 Prompt 的切片。
        graph_context: 图谱关系链。阶段 2~4 恒为空元组，阶段 5 填充。
        answer: 最终答案。只跑检索时为 None。
    """

    trace_id: str
    question: str
    # 实际用于召回与精排的查询文本。查询改写/HyDE 开启时与 question 不同；
    # 保留它，评测与调试才能判断「指标变化来自改写还是来自排序」。
    retrieval_query: str = ""
    recall_results: dict[RecallSource, tuple[RetrievedChunk, ...]] = field(
        default_factory=dict
    )
    ranked_chunk_ids: tuple[str, ...] = ()
    contexts: tuple[RetrievedChunk, ...] = ()
    graph_context: tuple[GraphPath, ...] = ()
    answer: Answer | None = None
    fused_chunk_ids: tuple[str, ...] = ()
    rerank_input_chunk_ids: tuple[str, ...] = ()
    evidence_required_hops: int = 0
    evidence_covered_hops: int = 0
    evidence_iteration_queries: int = 0
    evidence_completed_chunks: int = 0


@dataclass(frozen=True)
class RetrievalCompleted:
    """检索阶段完成事件。

    流式问答必须先告诉调用方「检索到了什么」，再开始生成。把它做成事件
    而不是让调用方先调 `retrieve` 再调生成，是为了让 API 层只消费一条事件流，
    不必知道检索与生成的先后细节。
    """

    state: RAGState


# 流式问答的事件联合。顺序即协议顺序：检索完成 → 若干文本增量 → 最终答案。
RAGStreamEvent = RetrievalCompleted | AnswerTextDelta | AnswerFinished


@dataclass(frozen=True)
class QueryUnderstood:
    """查询理解阶段完成事件。

    调试页需要知道「改写/HyDE 到底有没有真的跑」—— 开关打开但实现缺失时
    编排层会静默跳过，只看开关快照会误判。因此把实际生效情况放进事件。
    """

    question: str
    retrieval_query: str
    applied_rewrite: bool
    applied_hyde: bool
    elapsed_ms: float


@dataclass(frozen=True)
class RecallCompleted:
    """单路召回完成事件。

    按来源逐个产出而不是一次性给出全部：多路召回是并行的，谁先回来谁先
    点亮，画布才能反映真实进度而不是伪造的顺序。
    """

    source: RecallSource
    chunks: tuple[RetrievedChunk, ...]
    elapsed_ms: float


@dataclass(frozen=True)
class FusionCompleted:
    """融合阶段完成事件。

    `method` 记录实际走的路径：`single` 单路直出、`rrf` 倒数排名融合、
    `interleave` 关闭融合时的按名次交错降级。调试页据此解释「为什么没有
    RRF 分数」。
    """

    method: str
    chunks: tuple[RetrievedChunk, ...]
    elapsed_ms: float


@dataclass(frozen=True)
class RerankCompleted:
    """精排阶段完成事件。

    `applied=False` 表示开关关闭、未注入实现或精排失败后降级为融合顺序，
    此时 `chunks` 仍然是最终顺序，只是分数不是 cross-encoder 给的。
    """

    chunks: tuple[RetrievedChunk, ...]
    candidates: int
    applied: bool
    elapsed_ms: float


@dataclass(frozen=True)
class ContextsBuilt:
    """上下文截断完成事件：真正送进 Prompt 的那几条。"""

    chunks: tuple[RetrievedChunk, ...]
    elapsed_ms: float


@dataclass(frozen=True)
class GraphAugmented:
    """图谱增强完成事件。阶段 2~4 的 `paths` 恒为空。"""

    paths: tuple[GraphPath, ...]
    elapsed_ms: float


# 检索调试用的事件联合：阶段事件 + 收尾的完整状态。
RetrievalTraceEvent = (
    QueryUnderstood
    | RecallCompleted
    | FusionCompleted
    | RerankCompleted
    | ContextsBuilt
    | GraphAugmented
    | RetrievalCompleted
)


def _elapsed_ms(started: float) -> float:
    """把 `perf_counter` 起点换算成毫秒，保留一位小数。"""
    return round((perf_counter() - started) * 1000, 1)


class RAGPipeline:
    """检索生成流水线。"""

    def __init__(
        self,
        *,
        retrievers: dict[RecallSource, BaseRetriever],
        ablation: AblationConfig,
        augmenter: GraphAugmenter,
        generator: AnswerGenerator | None = None,
        fusion: BaseFusion | None = None,
        reranker: BaseReranker | None = None,
        query_rewriter: BaseQueryRewriter | None = None,
        hypothetical_document_generator: (
            BaseHypotheticalDocumentGenerator | None
        ) = None,
        top_k_by_source: dict[RecallSource, int] | None = None,
        fusion_top_k: int = 50,
        rerank_candidate_top_k: int = 50,
        rerank_output_top_k: int = 20,
        context_top_k: int = 5,
        tenant_id: str = "default",
        evidence_budget: EvidenceBudget | None = None,
    ) -> None:
        """初始化。

        Args:
            retrievers: 可用的召回实现。可以注册多于当前开关需要的路，
                由 `ablation` 决定实际执行哪些 —— 这样切换实验配置时
                不需要重新装配组件。
            ablation: 本次运行的消融开关快照。
            augmenter: 图谱增强器。阶段 2 传 `NoopGraphAugmenter`。
            generator: 答案生成器。只跑检索评测时可为 None。
            fusion: 多路融合实现。`enable_fusion=True` 时必须注入；
                为 None 时降级为「按名次交错拼接」。
            reranker: 精排实现。`enable_rerank=True` 时必须注入；
                为 None 时跳过精排并告警。
            query_rewriter: 查询改写实现。`enable_query_rewrite=True` 时
                必须注入；为 None 时跳过改写并告警。
            hypothetical_document_generator: HyDE 实现。
                `enable_hypothetical_document=True` 时必须注入；
                为 None 时跳过并告警。
            top_k_by_source: 每路召回数量。未提供的来源使用 30。
            fusion_top_k: 融合后保留的候选数。需要大于评测深度，
                否则 Recall@k 会被融合阶段的截断人为压低。
            rerank_candidate_top_k: 送进 cross-encoder 的候选数。
            rerank_output_top_k: 精排后保留的候选数。应大于等于评测深度。
            context_top_k: 送进 Prompt 的切片数量上限。
            tenant_id: 租户 ID。
            evidence_budget: 多跳策略的候选预算。省略时保持原流水线。
        """
        self._registry = RetrieverRegistry(retrievers)
        self._graph_retriever = retrievers.get(RecallSource.GRAPH)
        self._evidence_budget = evidence_budget
        self._ablation = ablation
        self._augmenter = augmenter
        self._generator = generator
        self._fusion = fusion
        self._reranker = reranker
        self._query_rewriter = query_rewriter
        self._hypothetical_document_generator = hypothetical_document_generator
        self._top_k_by_source = top_k_by_source or {}
        self._fusion_top_k = fusion_top_k
        self._rerank_candidate_top_k = rerank_candidate_top_k
        self._rerank_output_top_k = rerank_output_top_k
        self._context_top_k = context_top_k
        self._tenant_id = tenant_id
        self._warn_unimplemented_switches(ablation)

    @staticmethod
    def _warn_unimplemented_switches(ablation: AblationConfig) -> None:
        """告警「开关开启但当前阶段尚未实现」的配置。

        为什么不能静默忽略：评测报告会记录开关快照。若配置写着
        `enable_self_correction=true`，实际却没做自修正，指标就会被错误
        归因到自修正上。显式告警迫使使用者要么关掉开关，要么等阶段 6
        实现后再打开。
        """
        ignored: list[str] = []
        if ablation.enable_self_correction:
            ignored.append("enable_self_correction")
        if ignored:
            logger.warning(
                "以下开关在当前阶段尚未实现，本次被忽略",
                switches=ignored,
                hint="跑基线时建议显式 --disable 这些开关，保证报告与实际执行一致",
            )

    @property
    def ablation(self) -> AblationConfig:
        """当前运行的开关快照，评测报告直接取用。"""
        return self._ablation

    def retrieve(self, question: str, *, trace_id: str = "") -> RAGState:
        """只执行检索链路，不调用 LLM。

        实现上只是把 `stream_retrieve` 的事件流消费到底再取最终状态 ——
        检索逻辑只保留一份，避免「调试链路」与「正式链路」跑出两套行为。

        Args:
            question: 用户问题。
            trace_id: 追踪 ID。省略时读取当前上下文。

        Returns:
            包含分路召回结果与截断后上下文的中间状态。

        Raises:
            ConfigError: 开关组合不自洽，或没有可执行的召回来源。
            RetrievalError: 所有召回来源均失败。
        """
        state: RAGState | None = None
        for event in self.stream_retrieve(question, trace_id=trace_id):
            if isinstance(event, RetrievalCompleted):
                state = event.state
        if state is None:
            raise ShopkeeperBrainError("检索链路没有产出最终状态")
        return state

    def stream_retrieve(
        self,
        question: str,
        *,
        trace_id: str = "",
    ) -> Iterator[RetrievalTraceEvent]:
        """边执行检索边产出阶段事件。

        为什么要拆成生成器：检索调试页要按真实进度点亮画布，并看到融合后、
        精排后这些「中间态」。一次性返回最终状态做不到这两件事 —— 中间结果
        在直线流程里会被下一步覆盖掉。

        事件顺序固定为：`QueryUnderstood` → 若干 `RecallCompleted`（按完成
        顺序）→ `FusionCompleted` → `RerankCompleted` → `ContextsBuilt` →
        `GraphAugmented` → `RetrievalCompleted`。

        Args:
            question: 用户问题。
            trace_id: 追踪 ID。省略时读取当前上下文。

        Yields:
            各阶段完成事件，最后是携带完整 `RAGState` 的收尾事件。

        Raises:
            ConfigError: 开关组合不自洽，或没有可执行的召回来源。
            RetrievalError: 所有召回来源均失败。
        """
        resolved_trace_id = trace_id or get_trace_id()
        self._ablation.ensure_valid()

        started = perf_counter()
        retrieval_query = self._understand_query(question)
        yield QueryUnderstood(
            question=question,
            retrieval_query=retrieval_query,
            applied_rewrite=(
                self._ablation.enable_query_rewrite and self._query_rewriter is not None
            ),
            applied_hyde=(
                self._ablation.enable_hypothetical_document
                and self._hypothetical_document_generator is not None
            ),
            elapsed_ms=_elapsed_ms(started),
        )

        budget = self._evidence_budget
        hops = self._multi_hop_plan(question)
        extra = (
            budget.extra_per_hop * (len(hops) - 1)
            if budget and hops and self._ablation.enable_dynamic_top_k
            else 0
        )
        requested = self._requested_top_k()
        if extra:
            requested[RecallSource.GRAPH] += extra
        recall: dict[RecallSource, list[RetrievedChunk]] = {}
        for source, chunks, elapsed_ms in self._registry.retrieve_each(
            retrieval_query,
            requested,
            tenant_id=self._tenant_id,
        ):
            recall[source] = chunks
            yield RecallCompleted(
                source=source,
                chunks=tuple(chunks),
                elapsed_ms=elapsed_ms,
            )
        # 并行召回的完成顺序不固定，重排成注册顺序，保证日志、报告与前端
        # 展示稳定（否则同一份数据每次运行的分路顺序都可能不同）。
        recall = {
            source: recall[source]
            for source in self._registry.available_sources
            if source in recall
        }

        started = perf_counter()
        fusion_limit = self._fusion_top_k + extra
        candidate_limit = self._rerank_candidate_top_k + extra
        fused, method = self._fuse_with_graph_evidence(recall, fusion_limit)
        fusion_ms = _elapsed_ms(started)
        started = perf_counter()
        if hops and budget:
            ordered, applied, candidates, fused, queries, completed = (
                self._rank_with_evidence(
                    question,
                    hops,
                    recall,
                    fused,
                    fusion_limit,
                    candidate_limit,
                    budget,
                )
            )
        yield FusionCompleted(
            method=method,
            chunks=tuple(fused),
            elapsed_ms=fusion_ms,
        )

        if not (hops and budget):
            started = perf_counter()
            ordered, applied, candidates = self._rerank(fused, query=question)
            queries, completed = 0, 0
        yield RerankCompleted(
            chunks=tuple(ordered),
            candidates=candidates,
            applied=applied,
            elapsed_ms=_elapsed_ms(started),
        )

        started = perf_counter()
        contexts = self._select_context(ordered, bool(hops))
        covered_hops = len(hops) - len(missing_hops(hops, contexts))
        yield ContextsBuilt(chunks=tuple(contexts), elapsed_ms=_elapsed_ms(started))

        started = perf_counter()
        augmented = self._augment(question, contexts)
        graph_context = tuple(
            path
            for chunk in augmented
            if chunk.graph_paths
            for path in chunk.graph_paths
        )
        yield GraphAugmented(paths=graph_context, elapsed_ms=_elapsed_ms(started))

        logger.info(
            "检索完成",
            question_length=len(question),
            sources={str(source): len(items) for source, items in recall.items()},
            contexts=len(augmented),
            graph_paths=len(graph_context),
            evidence_required_hops=len(hops),
            evidence_covered_hops=covered_hops,
            evidence_iteration_queries=queries,
            trace_id=resolved_trace_id,
        )
        yield RetrievalCompleted(
            state=RAGState(
                trace_id=resolved_trace_id,
                question=question,
                retrieval_query=retrieval_query,
                recall_results={
                    source: tuple(items) for source, items in recall.items()
                },
                ranked_chunk_ids=tuple(chunk.chunk_id for chunk in ordered),
                contexts=tuple(augmented),
                graph_context=graph_context,
                fused_chunk_ids=tuple(chunk.chunk_id for chunk in fused),
                rerank_input_chunk_ids=tuple(
                    chunk.chunk_id for chunk in fused[:candidates]
                ),
                evidence_required_hops=len(hops),
                evidence_covered_hops=covered_hops,
                evidence_iteration_queries=queries,
                evidence_completed_chunks=completed,
            )
        )

    def stream_trace(
        self,
        question: str,
        *,
        trace_id: str = "",
        generate: bool = True,
    ) -> Iterator[RetrievalTraceEvent | AnswerTextDelta | AnswerFinished]:
        """检索阶段事件 + 可选的生成事件。

        检索调试页要画出「生成」节点，但调试的核心仍是检索，因此生成做成
        可选项：`generate=False` 时只产出检索阶段事件，零 LLM 成本。

        Args:
            question: 用户问题。
            trace_id: 追踪 ID。
            generate: 是否继续执行答案生成。

        Yields:
            检索阶段事件；`generate=True` 时追加文本增量与最终答案事件。

        Raises:
            ConfigError: `generate=True` 但未注入生成器。
        """
        state: RAGState | None = None
        for event in self.stream_retrieve(question, trace_id=trace_id):
            if isinstance(event, RetrievalCompleted):
                state = event.state
            yield event
        if not generate:
            return
        if self._generator is None:
            raise ConfigError("未注入 AnswerGenerator，无法执行生成步骤")
        if state is None:
            raise ShopkeeperBrainError("检索链路没有产出最终状态")
        yield from self._generator.stream_generate(
            question,
            list(state.contexts),
            trace_id=state.trace_id,
        )

    def ask(self, question: str, *, trace_id: str = "") -> RAGState:
        """执行完整问答链路，返回带答案的状态。

        Args:
            question: 用户问题。
            trace_id: 追踪 ID。

        Returns:
            检索状态 + 最终答案。

        Raises:
            ConfigError: 未注入生成器。
            GenerationError: LLM 调用失败。
        """
        state = self.retrieve(question, trace_id=trace_id)
        if self._generator is None:
            raise ConfigError("未注入 AnswerGenerator，无法执行生成步骤")
        answer = self._generator.generate(
            question,
            list(state.contexts),
            trace_id=state.trace_id,
        )
        return replace(state, answer=answer)

    def stream_answer(
        self,
        question: str,
        *,
        trace_id: str = "",
    ) -> Iterator[RAGStreamEvent]:
        """流式执行完整问答链路。

        事件顺序固定为：`RetrievalCompleted` → 若干 `AnswerTextDelta` →
        `AnswerFinished`。API 层据此先推送检索过程，再逐段推送答案。
        中间阶段事件在这里被丢弃 —— 聊天页只需要「检索完成」这一个信号，
        逐阶段明细留给检索调试接口。

        为什么检索不在异步事件循环里直接跑：BGE-M3 编码与 Milvus 检索都是
        同步阻塞调用，直接放在 async 函数里会卡住整个事件循环，其他请求
        只能排队。由调用方把整条事件流丢进线程执行，是阶段 4 的边界选择。

        Args:
            question: 用户问题。
            trace_id: 追踪 ID。

        Yields:
            检索完成事件、文本增量与最终答案。

        Raises:
            ConfigError: 未注入生成器。
            GenerationError: LLM 调用失败。
        """
        for event in self.stream_trace(question, trace_id=trace_id):
            if isinstance(event, (RetrievalCompleted, AnswerTextDelta, AnswerFinished)):
                yield event

    def _understand_query(self, question: str) -> str:
        """按开关执行查询理解，返回实际用于召回的查询文本。

        改写与 HyDE 是两项独立技术，可以同时开启：先改写补全约束，再基于
        改写后的查询生成假设文档。矩阵实验里它们分别与 D 组合，不会同时开，
        但实现上按顺序组合，避免出现「两个开关都打开时行为未定义」。

        Args:
            question: 用户原始问题。

        Returns:
            用于召回的查询文本。开关关闭或实现缺失时原样返回问题。
        """
        retrieval_query = question
        if self._ablation.enable_query_rewrite:
            if self._query_rewriter is None:
                logger.warning("开关要求查询改写，但未注入改写实现，跳过")
            else:
                retrieval_query = self._query_rewriter.rewrite(retrieval_query)

        if self._ablation.enable_hypothetical_document:
            if self._hypothetical_document_generator is None:
                logger.warning("开关要求 HyDE，但未注入生成实现，跳过")
            else:
                retrieval_query = self._hypothetical_document_generator.generate(
                    retrieval_query
                )
        return retrieval_query

    def _requested_top_k(self) -> dict[RecallSource, int]:
        """把开关转换成「每路要取多少条」。

        只返回开关开启的路；未注册的路由注册表统一告警并跳过。
        """
        requested: dict[RecallSource, int] = {}
        for source in self._ablation.enabled_recall_sources():
            requested[source] = self._top_k_by_source.get(source, 30)
        return requested

    def _multi_hop_plan(self, question: str) -> tuple[EvidenceHop, ...]:
        if not (
            self._evidence_budget
            and self._graph_retriever
            and self._ablation.enable_graph_recall
        ):
            return ()
        if not any(
            (
                self._ablation.enable_hop_aware_reranking,
                self._ablation.enable_graph_score_fusion,
                self._ablation.enable_dynamic_top_k,
                self._ablation.enable_iterative_retrieval,
                self._ablation.enable_evidence_completion,
            )
        ):
            return ()
        hops = evidence_hops(question)
        return hops if len(hops) > 1 else ()

    def _fuse_with_graph_evidence(
        self,
        recall: dict[RecallSource, list[RetrievedChunk]],
        limit: int,
    ) -> tuple[list[RetrievedChunk], str]:
        fused, method = self._fuse(recall, limit=limit)
        ids = {chunk.chunk_id for chunk in fused}
        evidence = [
            chunk
            for chunk in recall.get(RecallSource.GRAPH, ())
            if chunk.chunk_id in ids
        ]
        return merge_candidates(fused, evidence), method

    def _rank_with_evidence(
        self,
        question: str,
        hops: tuple[EvidenceHop, ...],
        recall: dict[RecallSource, list[RetrievedChunk]],
        fused: list[RetrievedChunk],
        fusion_limit: int,
        candidate_limit: int,
        budget: EvidenceBudget,
    ) -> tuple[list[RetrievedChunk], bool, int, list[RetrievedChunk], int, int]:
        """正常执行一轮排序，证据不足时仅对缺口执行一轮有界的补查。"""
        fused, completed = self._complete_evidence(fused, budget, candidate_limit)
        ordered, applied, candidates = self._rank_evidence_pass(
            question, hops, fused, candidate_limit, budget
        )
        queries = 0
        if self._ablation.enable_iterative_retrieval:
            context = self._select_context(ordered, True)
            missing = missing_hops(hops, context)[: budget.iteration_queries]
            if missing:
                queries = len(missing)
                if self._expand_missing_evidence(missing, context, recall, budget):
                    fused, _ = self._fuse_with_graph_evidence(recall, fusion_limit)
                    fused, completed = self._complete_evidence(
                        fused, budget, candidate_limit
                    )
                    ordered, applied, candidates = self._rank_evidence_pass(
                        question,
                        hops,
                        fused,
                        candidate_limit,
                        budget,
                    )
        return (
            ordered[: self._rerank_output_top_k],
            applied,
            candidates,
            fused,
            queries,
            completed,
        )

    def _select_context(
        self, ordered: list[RetrievedChunk], multi_hop: bool
    ) -> list[RetrievedChunk]:
        if multi_hop and self._ablation.enable_evidence_completion:
            return complete_context(ordered, self._context_top_k)
        return ordered[: self._context_top_k]

    def _complete_evidence(
        self,
        fused: list[RetrievedChunk],
        budget: EvidenceBudget,
        candidate_limit: int,
    ) -> tuple[list[RetrievedChunk], int]:
        if not (self._ablation.enable_evidence_completion and self._graph_retriever):
            return fused, 0
        try:
            seeds = sorted(fused, key=lambda chunk: chunk.graph_support <= 0)
            completion = self._graph_retriever.complete_evidence(
                seeds,
                limit=budget.completion_seeds,
                tenant_id=self._tenant_id,
            )
        except ShopkeeperBrainError as error:
            logger.warning("证据补全失败，保留原候选", error=str(error))
            return fused, 0
        merged = merge_candidates(fused, completion)
        by_id = {chunk.chunk_id: chunk for chunk in merged}
        group_ids = dict.fromkeys(
            item for chunk in completion for item in chunk.evidence_group
        )
        old_ids = {chunk.chunk_id for chunk in fused}
        completed_ids = dict.fromkeys(
            (
                *group_ids,
                *(
                    chunk.chunk_id
                    for chunk in completion
                    if chunk.chunk_id not in old_ids
                ),
            )
        )
        # 补全证据先进入精排候选，仍受总预算限制；后续语义评分决定是否进入上下文。
        protected = [by_id[item] for item in completed_ids if item in by_id][
            :candidate_limit
        ]
        return merge_candidates(protected, merged), len(completed_ids)

    def _rank_evidence_pass(
        self,
        question: str,
        hops: tuple[EvidenceHop, ...],
        fused: list[RetrievedChunk],
        candidate_limit: int,
        budget: EvidenceBudget,
    ) -> tuple[list[RetrievedChunk], bool, int]:
        originals = {chunk.chunk_id: chunk for chunk in fused}
        ranked, applied, candidates = self._rerank(
            scoring_chunks(fused),
            query=question,
            candidate_limit=candidate_limit,
            output_limit=candidate_limit,
        )
        ranked = [
            replace(chunk, text=originals[chunk.chunk_id].text) for chunk in ranked
        ]
        if self._ablation.enable_graph_score_fusion and any(
            chunk.graph_support > 0 for chunk in ranked
        ):
            ranked = graph_score_fusion(ranked, budget.graph_weight)
        if (
            self._ablation.enable_hop_aware_reranking
            and applied
            and self._reranker is not None
        ):
            try:
                ranked = hop_aware_order(
                    hops,
                    ranked,
                    self._reranker,
                    pool_size=budget.hop_candidates,
                    context_limit=self._context_top_k,
                )
            except ShopkeeperBrainError as error:
                logger.warning("跳数感知精排失败，保留全局排序", error=str(error))
        if self._ablation.enable_evidence_completion:
            selected = complete_context(ranked, self._context_top_k)
            ranked = merge_candidates(selected, ranked)
        return (
            [replace(chunk, rank=rank) for rank, chunk in enumerate(ranked, 1)],
            applied,
            candidates,
        )

    def _expand_missing_evidence(
        self,
        missing: tuple[EvidenceHop, ...],
        context: list[RetrievedChunk],
        recall: dict[RecallSource, list[RetrievedChunk]],
        budget: EvidenceBudget,
    ) -> bool:
        requested = {source: budget.iteration_candidates for source in recall}
        changed = False
        for hop in missing:
            try:
                found = self._registry.retrieve_all(
                    bridge_query(hop, context), requested, tenant_id=self._tenant_id
                )
            except ShopkeeperBrainError as error:
                logger.warning("迭代检索失败，保留首轮结果", error=str(error))
                continue
            for source, additions in found.items():
                existing = recall[source]
                merged = merge_candidates(existing, additions)
                changed |= merged != existing
                recall[source] = merged
        return changed

    def _fuse(
        self,
        recall: dict[RecallSource, list[RetrievedChunk]],
        *,
        limit: int | None = None,
    ) -> tuple[list[RetrievedChunk], str]:
        """把多路结果整理成一份候选列表，返回（候选, 实际使用的方法）。

        单路时保持召回顺序。多路且关闭融合时走降级路径：按名次交错拼接
        （dense#1、sparse#1、dense#2、sparse#2……），并去重。

        为什么降级路径用「交错」而不是「按原始分数排序」：
        稠密余弦相似度通常在 0~1，而稀疏内积是词权重乘积和，可能到几十。
        直接按原始分数排序等于让稀疏一路独占前排，测出来的是「量纲差异」
        而不是「稀疏召回有没有用」。归一化分数排序又已经是一种融合，
        会让 C 组的 RRF 失去对照。交错拼接不引入任何分数假设，是最纯粹的
        「多路结果都在场，但还没做融合」基线。

        方法名会随阶段事件发给调试页，前端据此解释「为什么这一段没有 RRF
        分数」，而不是让使用者猜。
        """
        if len(recall) <= 1:
            return [chunk for items in recall.values() for chunk in items], "single"
        if self._ablation.enable_fusion and self._fusion is not None:
            return self._fusion.fuse(recall, top_k=limit or self._fusion_top_k), "rrf"
        if self._ablation.enable_fusion:
            logger.warning(
                "开关要求融合，但未注入融合实现，降级为按名次交错拼接",
                sources=[str(source) for source in recall],
            )
        return self._interleave_by_rank(recall), "interleave"

    def _rerank(
        self,
        ordered: list[RetrievedChunk],
        *,
        query: str,
        candidate_limit: int | None = None,
        output_limit: int | None = None,
    ) -> tuple[list[RetrievedChunk], bool, int]:
        """按开关决定是否精排。

        Returns:
            （最终顺序, 精排是否真正生效, 送进精排的候选数）。开关关闭或
            精排失败降级时第二个元素为 False，调试页据此把节点标成「降级」。
        """
        output_limit = output_limit or self._rerank_output_top_k
        if not self._ablation.enable_rerank:
            return ordered, False, 0
        if self._reranker is None:
            logger.warning("开关要求精排，但未注入精排实现，保持融合顺序")
            return ordered, False, 0
        if len(ordered) <= 1:
            # 只有一条候选时重排没有意义，但精排模型的输出截断仍应生效，
            # 否则评测深度与生成上下文会随召回数量漂移。
            return ordered[:output_limit], True, len(ordered)

        candidates = ordered[: candidate_limit or self._rerank_candidate_top_k]
        try:
            return (
                self._reranker.rerank(
                    query,
                    candidates,
                    top_k=output_limit,
                ),
                True,
                len(candidates),
            )
        except ShopkeeperBrainError as error:
            # 精排是增强而非依赖。模型加载失败或推理异常时，保留融合顺序
            # 仍然能作答；若在这里抛错，一个可选组件会拖垮整个问答链路。
            logger.warning(
                "精排失败，降级为融合顺序",
                error=str(error),
                candidates=len(candidates),
            )
            return candidates[:output_limit], False, len(candidates)

    @staticmethod
    def _interleave_by_rank(
        recall: dict[RecallSource, list[RetrievedChunk]],
    ) -> list[RetrievedChunk]:
        """按名次交错拼接多路结果。

        Args:
            recall: 各路召回结果，允许某一路为空。

        Returns:
            去重后的候选列表，顺序为 dense#1、sparse#1、dense#2、sparse#2……
            同一 chunk 只保留首次出现的那一条。
        """
        merged: list[RetrievedChunk] = []
        seen: set[str] = set()
        longest = max((len(items) for items in recall.values()), default=0)
        for position in range(longest):
            for items in recall.values():
                if position >= len(items):
                    continue
                chunk = items[position]
                if chunk.chunk_id in seen:
                    continue
                seen.add(chunk.chunk_id)
                merged.append(chunk)
        return merged

    def _augment(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """执行图谱增强，失败时降级为原始结果。"""
        try:
            return self._augmenter.augment(question, chunks)
        except ShopkeeperBrainError as error:
            logger.warning(
                "图谱增强失败，降级为无图谱上下文",
                error=str(error),
            )
            return chunks
