"""检索生成流水线。

职责：串联「查询理解 → 召回 → 融合 → 精排 → 上下文截断 → 图谱增强 → 生成」，
把一次问答的中间状态与最终答案整理成 `RAGState`。

在分层中的位置：编排层 pipeline。只依赖能力层抽象（`BaseRetriever`、
`BaseLLM`、`GraphAugmenter`）与领域模型，具体实现由脚本入口注入。
阶段 6 起，`enable_self_correction=true` 时它也负责驱动
`orchestration/` 里的 LangGraph 状态图，**对外接口保持不变**。

设计要点：
- **为什么两条执行路径并存**：直线路径是阶段 2~5 的基线与回退路径。
  自修正开关关闭时行为必须与阶段 5 完全一致，因此不能为了「统一」把直线
  流程也塞进图里 —— 那样任何一个图层面的改动都会污染基线的可比性。
  两条路径共用 `recall` / `rank` 这两个步骤方法，检索逻辑只有一份。
- **为什么开关判断只出现在这里**：`AblationConfig` 是编排层的输入。
  召回实现、生成实现都不知道自己是否被启用，因此每个能力都能独立测试，
  新增一项技术也只需在这里多注册一路、多一个开关。
- **为什么检索与生成拆成两个方法**：评测只需要检索，不应为了跑 Recall
  去构造 LLM 客户端或消耗 API 额度。`retrieve` 可独立使用，
  `ask` 才要求注入生成器。
- **为什么图谱增强失败只降级不报错**：图谱是「增强」而非「依赖」。
  Neo4j 故障时仍应能用向量召回作答，否则可用性会被一个可选组件拖垮。
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any

from langgraph.graph.state import CompiledStateGraph

from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.agentic import AgenticConfig
from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.core.enums import AnswerStatus, RecallSource
from shopkeeper_brain.core.evidence import EvidenceBudget, EvidenceHop, evidence_hops
from shopkeeper_brain.core.product_scope import ProductScope
from shopkeeper_brain.core.retrieval import GraphPath, RetrievedChunk
from shopkeeper_brain.exceptions import ConfigError, ShopkeeperBrainError
from shopkeeper_brain.generation.generator import (
    AnswerFinished,
    AnswerGenerator,
    AnswerTextDelta,
)
from shopkeeper_brain.generation.prompts import REFUSAL_ANSWER
from shopkeeper_brain.knowledge_graph.augmenter import GraphAugmenter
from shopkeeper_brain.orchestration.builder import (
    NODE_EVALUATE_CONTEXT,
    NODE_FUSE_AND_RERANK,
    NODE_REFUSE,
    NODE_RETRIEVE,
    NODE_REWRITE,
    build_rag_graph,
    initial_state,
)
from shopkeeper_brain.orchestration.contracts import (
    RankOutcome,
    RecallOutcome,
    RewriteOutcome,
)
from shopkeeper_brain.orchestration.memory import get_checkpointer, resolve_thread_id
from shopkeeper_brain.orchestration.nodes.generate import ANSWER_DELTA_EVENT
from shopkeeper_brain.orchestration.quality import ContextQualityEvaluator
from shopkeeper_brain.orchestration.state import AgentRunContext
from shopkeeper_brain.pipeline.contextual_reranking import rerank_in_context
from shopkeeper_brain.pipeline.evidence import (
    bridge_query,
    complete_context,
    graph_score_fusion,
    merge_candidates,
    missing_hops,
    scoring_chunks,
    select_hop_evidence,
)
from shopkeeper_brain.pipeline.graph_coverage import graph_coverage_order
from shopkeeper_brain.query.base import (
    BaseHypotheticalDocumentGenerator,
    BaseQueryRewriter,
)
from shopkeeper_brain.rerank.base import BaseReranker
from shopkeeper_brain.retrieval.base import BaseRetriever
from shopkeeper_brain.retrieval.fusion.base import BaseFusion
from shopkeeper_brain.retrieval.registry import RetrieverRegistry
from shopkeeper_brain.storage.base import BaseVectorStore
from shopkeeper_brain.utils.logging import get_logger, get_trace_id

logger = get_logger(__name__)


@dataclass(frozen=True)
class RAGState:
    """一次问答的完整中间状态。

    阶段 6 的图状态（`orchestration/state.py`）只放原始类型，最后由这里
    转成不可变快照对外暴露 —— 这样「图怎么存状态」与「调用方看到什么」
    两件事可以分开演进，API 与评测的取数方式不随图层改动而变。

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
    # 单独保留整题精排，才能量化按跳和证据覆盖究竟救回了多少条图证据。
    semantic_chunk_ids: tuple[str, ...] | None = None
    # 仅暴露不可变的文档 ID，避免把底层过滤表达式带进 API 或评测报告。
    scoped_doc_ids: tuple[str, ...] = ()
    evidence_required_hops: int = 0
    evidence_covered_hops: int = 0
    evidence_iteration_queries: int = 0
    evidence_completed_chunks: int = 0
    # ── 自修正（阶段 6） ──
    # 以下四个字段在不启用自修正时保持默认值，因此阶段 5 的报告结构不变。
    # `llm_calls` 记的是本次问答累计调用次数（查询改写 + HyDE + 生成），
    # 报告要用它回答「自修正带来的指标提升值不值这些额外调用」。
    attempts: int = 1
    llm_calls: int = 0
    refused: bool = False
    quality_score: float = 0.0


@dataclass(frozen=True)
class _RankingPass:
    """单轮排序快照。区分模型看到的输入、模型原始名次和最终名次。

    证据补全会把原本没有进入融合榜的切片送去打分。若仅用融合榜的
    前 N 个 ID 反推精排输入，评测可能把候选缺失错误地归因给模型。
    """

    ordered: tuple[RetrievedChunk, ...]
    input_ids: tuple[str, ...]
    semantic_ids: tuple[str, ...] | None
    applied: bool
    completed: int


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
    # 第几轮查询（从 1 开始）。直线路径恒为 1；自修正开启时重试会递增，
    # 调试页据此把画布重置后重新点亮，否则第二轮会「全部节点已亮」看不出重试。
    attempt: int = 1


@dataclass(frozen=True)
class RecallCompleted:
    """单路召回完成事件。

    按来源逐个产出而不是一次性给出全部：多路召回是并行的，谁先回来谁先
    点亮，画布才能反映真实进度而不是伪造的顺序。
    """

    source: RecallSource
    chunks: tuple[RetrievedChunk, ...]
    elapsed_ms: float
    attempt: int = 1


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
    attempt: int = 1


@dataclass(frozen=True)
class RerankCompleted:
    """精排阶段完成事件。

    `chunks` 只含最终榜。另给出实际输入和整题模型原始榜的 ID，
    调试页就能追踪一段原文在何处掉榜，且不必再次传输全部正文。
    模型未执行或打分失败时，`semantic_ids` 留空，`applied` 为 False。
    """

    chunks: tuple[RetrievedChunk, ...]
    candidates: int
    applied: bool
    elapsed_ms: float
    attempt: int = 1
    input_ids: tuple[str, ...] = ()
    semantic_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class ContextsBuilt:
    """上下文截断完成事件：真正送进 Prompt 的那几条。"""

    chunks: tuple[RetrievedChunk, ...]
    elapsed_ms: float
    attempt: int = 1


@dataclass(frozen=True)
class GraphAugmented:
    """图谱增强完成事件。阶段 2~4 的 `paths` 恒为空。"""

    paths: tuple[GraphPath, ...]
    elapsed_ms: float
    attempt: int = 1


@dataclass(frozen=True)
class ContextEvaluated:
    """上下文质量闸门的判定结果。

    这是自修正闭环里唯一「决定要不要重试」的阶段，调试页必须能看到
    「这一轮为什么没通过」：只显示重试次数，使用者无法判断是阈值定得太严，
    还是检索真的打偏了。
    """

    score: float
    passed: bool
    reasons: tuple[str, ...]
    elapsed_ms: float
    attempt: int = 1


# 检索调试用的事件联合：阶段事件 + 收尾的完整状态。
RetrievalTraceEvent = (
    QueryUnderstood
    | RecallCompleted
    | FusionCompleted
    | RerankCompleted
    | ContextsBuilt
    | GraphAugmented
    | ContextEvaluated
    | RetrievalCompleted
)


def _elapsed_ms(started: float) -> float:
    """把 `perf_counter` 起点换算成毫秒，保留一位小数。"""
    return round((perf_counter() - started) * 1000, 1)


def _node_elapsed(payload: dict[str, Any]) -> float:
    """从节点更新里取出该节点自己的耗时。

    节点耗时只能由节点自己测量（它知道自己的起止点），因此写在
    `node_log` 的最后一条里。调用方要把它翻译成对外事件时就得从这里取，
    否则阶段事件会缺一个「这一步花了多久」的字段。
    """
    entries = payload.get("node_log") or []
    if entries and isinstance(entries[-1], dict):
        return float(entries[-1].get("elapsed_ms", 0.0))
    return 0.0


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
        product_catalog: BaseVectorStore | None = None,
        agentic: AgenticConfig | None = None,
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
            product_catalog: 从现有索引读取适用型号和图谱锚点。未提供时保持全库检索。
            evidence_budget: 多跳策略的候选预算。省略时保持原流水线。
            agentic: 自修正参数快照（重试次数、质量阈值、记忆轮数等）。
                省略时使用 `AgenticConfig()` 的默认值，行为与阶段 5 一致。
                作为一个整体注入而不是逐字段传参：这些数值共同决定「环」
                的成本，分开传容易出现「改了阈值但忘了改指纹」。
        """
        self._registry = RetrieverRegistry(retrievers)
        self._graph_retriever = retrievers.get(RecallSource.GRAPH)
        self._evidence_budget = evidence_budget
        self._product_catalog = product_catalog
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
        self._agentic = agentic or AgenticConfig()
        self._quality_evaluator = ContextQualityEvaluator(
            threshold=self._agentic.context_quality_threshold,
            min_strength=self._agentic.context_quality_min_strength,
            min_coverage=self._agentic.context_quality_min_coverage,
        )
        # 图按需构建：只在自修正开启时才编译，关闭时完全不碰 orchestration
        # 的运行期对象。这不是性能优化，而是为了「关闭开关后行为与阶段 5
        # 完全一致」可被单测断言 —— 连图的构造都不该发生。
        self._graph: CompiledStateGraph | None = None
        self._retrieval_graph: CompiledStateGraph | None = None

    @property
    def ablation(self) -> AblationConfig:
        """当前运行的开关快照，评测报告直接取用。"""
        return self._ablation

    @property
    def agentic(self) -> AgenticConfig:
        """当前运行的自修正参数快照，与开关一起写入报告指纹。"""
        return self._agentic

    def rewrite(
        self,
        question: str,
        *,
        history: Sequence[dict[str, str]] = (),
        hint: str = "",
        attempt: int = 1,
    ) -> RewriteOutcome:
        """图节点调用的查询理解入口。

        与 `_understand_query` 的差异：
        - 首轮仍由 `enable_query_rewrite` 决定是否改写（保持 E 组可回退）；
        - 重试轮**必定**改写，并把上一轮的失败原因与多轮历史一起交给改写器。

        为什么重试改写不受 `enable_query_rewrite` 约束：无条件改写被阶段 3
        证明无收益，所以默认关闭；而自修正里的改写是「按失败原因定向修正」，
        不是重复做同一件事。如果重试也跳过改写，环就退化成「用同一查询再检索
        两次」，指标不会变而延迟翻倍 —— 那样报告会得出「自修正没用」的错误结论。

        Args:
            question: 用户原始问题。
            history: 多轮历史，供追问解析。
            hint: 上一轮不合格的原因，首轮为空。
            attempt: 轮次，从 1 开始。

        Returns:
            改写结果，含实际生效标记与 LLM 调用次数。
        """
        started = perf_counter()
        retry = attempt > 1
        query = question
        applied_rewrite = False
        applied_hyde = False
        llm_calls = 0

        rewriter = self._query_rewriter
        if self._ablation.enable_query_rewrite or retry:
            if rewriter is None:
                logger.warning(
                    "需要查询改写但未注入改写实现，使用原始问题",
                    retry=retry,
                )
            else:
                query = rewriter.rewrite_with_context(
                    question,
                    history=history,
                    hint=hint,
                )
                applied_rewrite = True
                llm_calls += 1

        if self._ablation.enable_hypothetical_document:
            generator = self._hypothetical_document_generator
            if generator is None:
                logger.warning("开关要求 HyDE，但未注入生成实现，跳过")
            else:
                query = generator.generate(query)
                applied_hyde = True
                llm_calls += 1

        return RewriteOutcome(
            query=query,
            applied_rewrite=applied_rewrite,
            applied_hyde=applied_hyde,
            llm_calls=llm_calls,
            elapsed_ms=_elapsed_ms(started),
            basis="retry" if retry else "initial",
        )

    def recall(self, question: str, retrieval_query: str) -> RecallOutcome:
        """执行一轮多路召回。

        这个方法是阶段 6 从 `stream_retrieve` 里抽出来的：直线路径与图路径
        共用同一份召回逻辑，避免「图里的召回」和「基线里的召回」慢慢跑偏 ——
        一旦跑偏，H 组与 G 组的指标差异就不再只来自自修正。

        为什么把结果收进一个对象而不是直接 yield 事件：图的一轮召回必须
        作为整体交给排序节点，而生成器无法「边 yield 事件边返回聚合结果」。

        Args:
            question: 用户原始问题，用于识别多跳子问题。
            retrieval_query: 实际送进检索的查询文本。

        Returns:
            分路召回结果、每路耗时与多跳预算。
        """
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

        started = perf_counter()
        # 范围取自原始问题，不能让改写或假设文档引入的型号成为硬约束。
        scope = None
        if self._ablation.enable_product_scope and self._product_catalog is not None:
            try:
                scope = self._product_catalog.resolve_product_scope(
                    question, tenant_id=self._tenant_id
                )
            except ShopkeeperBrainError as error:
                logger.warning("型号目录读取失败，退回全库检索", error=str(error))
        collected: dict[RecallSource, list[RetrievedChunk]] = {}
        elapsed_by_source: dict[RecallSource, float] = {}
        for source, chunks, elapsed_ms in self._registry.retrieve_each(
            retrieval_query,
            requested,
            tenant_id=self._tenant_id,
            scope=scope,
        ):
            collected[source] = chunks
            elapsed_by_source[source] = elapsed_ms

        # 并行召回的完成顺序不固定，重排成注册顺序，保证日志、报告与前端
        # 展示稳定（否则同一份数据每次运行的分路顺序都可能不同）。
        results = {
            source: tuple(collected[source])
            for source in self._registry.available_sources
            if source in collected
        }
        return RecallOutcome(
            results=results,
            per_source_elapsed=tuple(
                (source, elapsed_by_source[source])
                for source in self._registry.available_sources
                if source in elapsed_by_source
            ),
            hops=hops,
            extra=extra,
            scope=scope,
            elapsed_ms=_elapsed_ms(started),
        )

    def rank(self, question: str, recall: RecallOutcome) -> RankOutcome:
        """融合、精排并构建上下文。

        与 `recall` 一样，这是直线路径与图路径的共用步骤。各阶段耗时单独
        返回，因为「重试一次到底慢在哪」必须能回答：融合是毫秒级，
        精排是百毫秒级，两者混成一个数字就无法定位延迟来源。

        Args:
            question: 用户原始问题（精排需要原文，不能用改写后的查询）。
            recall: 本轮召回结果。

        Returns:
            融合/精排/上下文/图谱增强的完整结果。
        """
        recall_map: dict[RecallSource, list[RetrievedChunk]] = {
            source: list(items) for source, items in recall.results.items()
        }
        hops = recall.hops
        budget = self._evidence_budget
        extra = recall.extra
        fusion_limit = self._fusion_top_k + extra
        candidate_limit = self._rerank_candidate_top_k + extra

        started = perf_counter()
        fused, method = self._fuse_with_graph_evidence(recall_map, fusion_limit)
        fusion_ms = _elapsed_ms(started)

        started = perf_counter()
        ranking = self._rank_evidence_pass(question, hops, fused, candidate_limit)
        queries = 0
        if hops and budget and self._ablation.enable_iterative_retrieval:
            context = self._select_context(list(ranking.ordered), True)
            missing = missing_hops(hops, context)[: budget.iteration_queries]
            queries = len(missing)
            if missing and self._expand_missing_evidence(
                missing, context, recall_map, budget, recall.scope
            ):
                # 有新证据才重跑。所有名次和精排输入都来自同一轮快照。
                fused, method = self._fuse_with_graph_evidence(recall_map, fusion_limit)
                ranking = self._rank_evidence_pass(
                    question, hops, fused, candidate_limit
                )
        rerank_ms = _elapsed_ms(started)

        started = perf_counter()
        contexts = self._select_context(list(ranking.ordered), bool(hops))
        covered_hops = len(hops) - len(missing_hops(hops, contexts))
        context_ms = _elapsed_ms(started)

        started = perf_counter()
        augmented = self._augment(question, contexts)
        graph_context = tuple(
            path
            for chunk in augmented
            if chunk.graph_paths
            for path in chunk.graph_paths
        )
        return RankOutcome(
            fused=tuple(fused),
            ordered=ranking.ordered,
            contexts=tuple(augmented),
            graph_context=graph_context,
            method=method,
            rerank_applied=ranking.applied,
            rerank_candidates=len(ranking.input_ids),
            rerank_input_ids=ranking.input_ids,
            semantic_ids=ranking.semantic_ids,
            covered_hops=covered_hops,
            iteration_queries=queries,
            completed_chunks=ranking.completed,
            fusion_ms=fusion_ms,
            rerank_ms=rerank_ms,
            context_ms=context_ms,
            augment_ms=_elapsed_ms(started),
        )

    def stream_generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        *,
        trace_id: str = "",
    ) -> Iterator[AnswerTextDelta | AnswerFinished]:
        """生成节点的能力入口，直接转发给注入的生成器。

        Raises:
            ConfigError: 未注入生成器。
        """
        if self._generator is None:
            raise ConfigError("未注入 AnswerGenerator，无法执行生成步骤")
        return self._generator.stream_generate(
            question,
            list(contexts),
            trace_id=trace_id,
        )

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

        事件顺序固定为：`QueryUnderstood` → 若干 `RecallCompleted` →
        `FusionCompleted` → `RerankCompleted` → `ContextsBuilt` →
        `GraphAugmented` → `RetrievalCompleted`。启用自修正时，每一轮重试会
        重复一遍上述中间事件（`QueryUnderstood` 起），调试页因此能直接看到
        「重试了几次、每轮召回什么」—— 这正是验收要求的「重试可见」。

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

        if self._ablation.enable_self_correction:
            yield from self._stream_retrieve_via_graph(
                question, trace_id=resolved_trace_id
            )
            return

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

        recall_outcome = self.recall(question, retrieval_query)
        for source, elapsed_ms in recall_outcome.per_source_elapsed:
            yield RecallCompleted(
                source=source,
                chunks=recall_outcome.results.get(source, ()),
                elapsed_ms=elapsed_ms,
            )

        rank_outcome = self.rank(question, recall_outcome)
        yield FusionCompleted(
            method=rank_outcome.method,
            chunks=rank_outcome.fused,
            elapsed_ms=rank_outcome.fusion_ms,
        )
        yield RerankCompleted(
            chunks=rank_outcome.ordered,
            candidates=rank_outcome.rerank_candidates,
            input_ids=rank_outcome.rerank_input_ids,
            semantic_ids=rank_outcome.semantic_ids,
            applied=rank_outcome.rerank_applied,
            elapsed_ms=rank_outcome.rerank_ms,
        )
        yield ContextsBuilt(
            chunks=rank_outcome.contexts,
            elapsed_ms=rank_outcome.context_ms,
        )
        yield GraphAugmented(
            paths=rank_outcome.graph_context,
            elapsed_ms=rank_outcome.augment_ms,
        )

        logger.info(
            "检索完成",
            question_length=len(question),
            sources={
                str(source): len(items)
                for source, items in recall_outcome.results.items()
            },
            contexts=len(rank_outcome.contexts),
            graph_paths=len(rank_outcome.graph_context),
            evidence_required_hops=len(recall_outcome.hops),
            evidence_covered_hops=rank_outcome.covered_hops,
            evidence_iteration_queries=rank_outcome.iteration_queries,
            trace_id=resolved_trace_id,
        )
        yield RetrievalCompleted(
            state=self._build_state(
                question=question,
                trace_id=resolved_trace_id,
                retrieval_query=retrieval_query,
                recall=recall_outcome,
                rank=rank_outcome,
            )
        )

    def _build_state(
        self,
        *,
        question: str,
        trace_id: str,
        retrieval_query: str,
        recall: RecallOutcome | None,
        rank: RankOutcome | None,
        attempts: int = 1,
        llm_calls: int = 0,
        refused: bool = False,
        quality_score: float = 0.0,
    ) -> RAGState:
        """把召回/排序结果与图状态拼成对外的不可变快照。

        直线路径与图路径共用它，保证同一个字段在两条路径上含义一致 ——
        否则评测报告跨组对比时会拿到不可比的数字。

        Args:
            question: 用户原始问题。
            trace_id: 追踪 ID。
            retrieval_query: 实际用于召回的查询。
            recall: 召回结果，允许为 None（拒答前没有任何一轮成功召回）。
            rank: 排序结果，允许为 None。
            attempts: 已执行的检索轮次。
            llm_calls: 累计 LLM 调用次数。
            refused: 是否拒答。
            quality_score: 上下文质量综合分。

        Returns:
            `RAGState` 快照。
        """
        hops = recall.hops if recall is not None else ()
        return RAGState(
            trace_id=trace_id,
            question=question,
            retrieval_query=retrieval_query,
            recall_results=dict(recall.results) if recall is not None else {},
            ranked_chunk_ids=(
                tuple(chunk.chunk_id for chunk in rank.ordered)
                if rank is not None
                else ()
            ),
            contexts=rank.contexts if rank is not None else (),
            graph_context=rank.graph_context if rank is not None else (),
            fused_chunk_ids=(
                tuple(chunk.chunk_id for chunk in rank.fused)
                if rank is not None
                else ()
            ),
            rerank_input_chunk_ids=rank.rerank_input_ids if rank else (),
            semantic_chunk_ids=rank.semantic_ids if rank else None,
            scoped_doc_ids=recall.scope.doc_ids if recall and recall.scope else (),
            evidence_required_hops=len(hops),
            evidence_covered_hops=rank.covered_hops if rank is not None else 0,
            evidence_iteration_queries=(
                rank.iteration_queries if rank is not None else 0
            ),
            evidence_completed_chunks=(
                rank.completed_chunks if rank is not None else 0
            ),
            attempts=attempts,
            llm_calls=llm_calls,
            refused=refused,
            quality_score=quality_score,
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
        if state.refused:
            # 自修正耗尽预算时答案是确定的拒答文案。此时再调用生成器只会
            # 用「质量不合格的上下文」硬凑一段答案，与拒答结论自相矛盾。
            refusal = Answer(
                text=REFUSAL_ANSWER,
                status=AnswerStatus.REFUSED,
                refused_reason=f"上下文质量分 {state.quality_score:.2f}，检索 "
                f"{state.attempts} 轮后仍不达标",
                trace_id=state.trace_id,
            )
            yield AnswerTextDelta(refusal.text)
            yield AnswerFinished(refusal)
            return
        yield from self._generator.stream_generate(
            question,
            list(state.contexts),
            trace_id=state.trace_id,
        )

    def ask(
        self,
        question: str,
        *,
        trace_id: str = "",
        thread_id: str = "",
    ) -> RAGState:
        """执行完整问答链路，返回带答案的状态。

        Args:
            question: 用户问题。
            trace_id: 追踪 ID。
            thread_id: 会话 ID。仅自修正开启时用于多轮记忆；为空时本次
                问答不读写任何历史（评测与单轮调用都属于这种情况）。

        Returns:
            检索状态 + 最终答案。

        Raises:
            ConfigError: 未注入生成器。
            GenerationError: LLM 调用失败。
        """
        if self._ablation.enable_self_correction:
            return self._ask_via_graph(question, trace_id=trace_id, thread_id=thread_id)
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
        thread_id: str = "",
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
            thread_id: 会话 ID，用于多轮记忆（仅自修正开启时生效）。

        Yields:
            检索完成事件、文本增量与最终答案。

        Raises:
            ConfigError: 未注入生成器。
            GenerationError: LLM 调用失败。
        """
        if self._ablation.enable_self_correction:
            yield from self._stream_answer_via_graph(
                question, trace_id=trace_id or get_trace_id(), thread_id=thread_id
            )
            return
        for event in self.stream_trace(question, trace_id=trace_id):
            if isinstance(event, (RetrievalCompleted, AnswerTextDelta, AnswerFinished)):
                yield event

    def _build_graph(self, *, answer_enabled: bool, with_memory: bool):
        """构造（并缓存）状态图。

        为什么要分别缓存两张图：检索评测用的图不包含生成节点，
        若与生产图共用一份，评测就会为了拿检索指标而调用 LLM；
        而带记忆的图会让评测的每一题都继承上一题的历史，
        指标直接被污染。

        Args:
            answer_enabled: 是否包含生成与落地校验节点。
            with_memory: 是否挂载检查点。

        Returns:
            已编译的图。
        """
        cached = (
            self._graph if answer_enabled and with_memory else self._retrieval_graph
        )
        if cached is not None:
            return cached
        graph = build_rag_graph(
            services=self,
            quality=self._quality_evaluator,
            max_retry=self._agentic.max_retry,
            history_turns=self._agentic.history_turns,
            grounding_min_overlap=self._agentic.grounding_min_overlap,
            answer_enabled=answer_enabled,
            checkpointer=get_checkpointer() if with_memory else None,
        )
        if answer_enabled and with_memory:
            self._graph = graph
        else:
            self._retrieval_graph = graph
        return graph

    def _new_run_context(self) -> AgentRunContext:
        """构造一次运行的上下文。

        每次都新建：上下文承载本轮的重对象（召回结果、上下文、答案），
        复用会让上一轮的结果残留，表现为「这题明明没召回却拿到了上次的答案」。
        """
        return AgentRunContext(
            services=self,
            quality=self._quality_evaluator,
            history_turns=self._agentic.history_turns,
            max_retry=self._agentic.max_retry,
            grounding_min_overlap=self._agentic.grounding_min_overlap,
        )

    def _stream_retrieve_via_graph(
        self,
        question: str,
        *,
        trace_id: str,
    ) -> Iterator[RetrievalTraceEvent]:
        """用图执行检索阶段，并把节点产出翻译成原有的阶段事件。

        为什么不让节点直接产出这些事件类：事件类是 pipeline 的对外视图
        模型，若由 orchestration 构造，编排层就会依赖 pipeline 的类型，
        形成双向依赖。翻译集中在这里，编排层保持对视图模型一无所知。

        Args:
            question: 用户问题。
            trace_id: 追踪 ID。

        Yields:
            与直线路径相同结构的阶段事件；重试时按轮重复。
        """
        graph = self._build_graph(answer_enabled=False, with_memory=False)
        context = self._new_run_context()
        merged: dict[str, Any] = {}
        for update in graph.stream(
            initial_state(
                question=question,
                trace_id=trace_id,
                max_retry=self._agentic.max_retry,
            ),
            {"configurable": {"thread_id": resolve_thread_id("")}},
            context=context,
            stream_mode="updates",
        ):
            for node, payload in update.items():
                merged.update(payload or {})
                yield from self._translate_retrieval_update(
                    node=node,
                    payload=payload or {},
                    merged=merged,
                    context=context,
                    question=question,
                    trace_id=trace_id,
                )

        if not merged.get("status"):
            raise ShopkeeperBrainError("检索图没有产出最终状态")
        yield RetrievalCompleted(
            state=self._build_state(
                question=question,
                trace_id=trace_id,
                retrieval_query=str(merged.get("retrieval_query", "")),
                recall=context.recall,
                rank=context.rank,
                attempts=int(merged.get("attempts", 1)),
                llm_calls=int(merged.get("llm_calls", 0)),
                refused=bool(merged.get("refused")),
                quality_score=float(merged.get("quality_score", 0.0)),
            )
        )

    def _translate_retrieval_update(
        self,
        *,
        node: str,
        payload: dict[str, Any],
        merged: dict[str, Any],
        context: AgentRunContext,
        question: str,
        trace_id: str,
    ) -> Iterator[RetrievalTraceEvent]:
        """把单个节点的更新翻译成阶段事件。

        Args:
            node: 节点名。
            payload: 该节点的状态更新。
            merged: 到目前为止合并后的状态。
            context: 运行期上下文。
            question: 用户问题。
            trace_id: 追踪 ID。

        Yields:
            对应的阶段事件；不需要对外暴露的节点不产出。
        """
        # merged 里已经合并了本节点的更新，因此 attempt 表示「刚刚完成的是第几轮」。
        # 直线路径不会走到这里，所有事件的 attempt 保持默认 1。
        attempt = int(merged.get("attempts", 1))
        if node == NODE_REWRITE:
            yield QueryUnderstood(
                question=question,
                retrieval_query=str(merged.get("retrieval_query", "")),
                applied_rewrite=bool(merged.get("rewrite_applied")),
                applied_hyde=bool(merged.get("rewrite_hyde_applied")),
                elapsed_ms=_node_elapsed(payload),
                attempt=attempt,
            )
        elif node == NODE_RETRIEVE and context.recall is not None:
            for source, elapsed_ms in context.recall.per_source_elapsed:
                yield RecallCompleted(
                    source=source,
                    chunks=context.recall.results.get(source, ()),
                    elapsed_ms=elapsed_ms,
                    attempt=attempt,
                )
        elif node == NODE_FUSE_AND_RERANK and context.rank is not None:
            rank = context.rank
            yield FusionCompleted(
                method=rank.method,
                chunks=rank.fused,
                elapsed_ms=rank.fusion_ms,
                attempt=attempt,
            )
            yield RerankCompleted(
                chunks=rank.ordered,
                candidates=rank.rerank_candidates,
                input_ids=rank.rerank_input_ids,
                semantic_ids=rank.semantic_ids,
                applied=rank.rerank_applied,
                elapsed_ms=rank.rerank_ms,
                attempt=attempt,
            )
            yield ContextsBuilt(
                chunks=rank.contexts,
                elapsed_ms=rank.context_ms,
                attempt=attempt,
            )
            yield GraphAugmented(
                paths=rank.graph_context,
                elapsed_ms=rank.augment_ms,
                attempt=attempt,
            )
        elif node == NODE_EVALUATE_CONTEXT:
            yield ContextEvaluated(
                score=float(merged.get("quality_score", 0.0)),
                passed=bool(merged.get("quality_passed")),
                reasons=tuple(merged.get("quality_reasons") or ()),
                elapsed_ms=_node_elapsed(payload),
                attempt=attempt,
            )

    def _stream_answer_via_graph(
        self,
        question: str,
        *,
        trace_id: str,
        thread_id: str,
    ) -> Iterator[RAGStreamEvent]:
        """用图执行完整问答，并把结果翻译成原有的问答事件。

        为什么 `RetrievalCompleted` 在 `evaluate_context` 通过时立即发出：
        它是「检索结束了，马上开始回答」的信号。等到整张图结束再发，
        前端会先收到一大堆文本增量、最后才拿到引用，UI 顺序会错乱。

        Args:
            question: 用户问题。
            trace_id: 追踪 ID。
            thread_id: 会话 ID。

        Yields:
            `RetrievalCompleted`、文本增量与最终答案。
        """
        if self._generator is None:
            raise ConfigError("未注入 AnswerGenerator，无法执行生成步骤")
        graph = self._build_graph(answer_enabled=True, with_memory=True)
        context = self._new_run_context()
        merged: dict[str, Any] = {}
        emitted = False

        for mode, payload in graph.stream(
            initial_state(
                question=question,
                trace_id=trace_id,
                max_retry=self._agentic.max_retry,
            ),
            {"configurable": {"thread_id": resolve_thread_id(thread_id)}},
            context=context,
            stream_mode=["updates", "custom"],
        ):
            if mode == "custom":
                if (
                    isinstance(payload, dict)
                    and payload.get("type") == ANSWER_DELTA_EVENT
                ):
                    if not emitted:
                        emitted = True
                        yield RetrievalCompleted(
                            state=self._graph_state(question, trace_id, merged, context)
                        )
                    yield AnswerTextDelta(str(payload.get("text", "")))
                continue

            assert isinstance(payload, dict)
            for node, update in payload.items():
                merged.update(update or {})
                if emitted:
                    continue
                if node == NODE_REFUSE or (
                    node == NODE_EVALUATE_CONTEXT and merged.get("quality_passed")
                ):
                    emitted = True
                    yield RetrievalCompleted(
                        state=self._graph_state(question, trace_id, merged, context)
                    )

        answer = context.answer
        if answer is None:
            raise ShopkeeperBrainError("问答图没有产出最终答案")
        if answer.is_refused:
            # 拒答文案由节点直接写进状态，没有经过生成器的流，需要补一段
            # 文本增量，否则前端只会收到「结束」而看不到拒答内容。
            yield AnswerTextDelta(answer.text)
        yield AnswerFinished(answer)

    def _graph_state(
        self,
        question: str,
        trace_id: str,
        merged: dict[str, Any],
        context: AgentRunContext,
    ) -> RAGState:
        """从图状态与上下文构造对外快照。"""
        return self._build_state(
            question=question,
            trace_id=trace_id,
            retrieval_query=str(merged.get("retrieval_query", "")),
            recall=context.recall,
            rank=context.rank,
            attempts=int(merged.get("attempts", 1)),
            llm_calls=int(merged.get("llm_calls", 0)),
            refused=bool(merged.get("refused")),
            quality_score=float(merged.get("quality_score", 0.0)),
        )

    def _ask_via_graph(
        self,
        question: str,
        *,
        trace_id: str,
        thread_id: str,
    ) -> RAGState:
        """用图执行一次问答并返回最终状态。

        不直接 `graph.invoke` 的原因：`invoke` 返回的是图状态字典，
        里面没有上下文里的重对象。走事件流可以复用 `_stream_answer_via_graph`
        的翻译逻辑，保证「流式」与「一次性」两条入口拿到一致的 `RAGState`。
        """
        state: RAGState | None = None
        answer: Answer | None = None
        for event in self._stream_answer_via_graph(
            question,
            trace_id=trace_id or get_trace_id(),
            thread_id=thread_id,
        ):
            if isinstance(event, RetrievalCompleted):
                state = event.state
            elif isinstance(event, AnswerFinished):
                answer = event.answer
        if state is None:
            raise ShopkeeperBrainError("问答图没有产出检索状态")
        return replace(state, answer=answer)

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
                self._ablation.enable_graph_coverage,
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
    ) -> _RankingPass:
        """统一整题与多跳精排，所有证据选择都在截断前完成。"""
        budget = self._evidence_budget
        candidates = fused
        completed = 0
        if hops and budget:
            candidates, completed = self._complete_evidence(
                fused, budget, candidate_limit
            )

        # 精排器通常只输出前二十条，但一条证据可能只回答问题的一半。
        # 在同样的输入预算内先保留全部得分，给按跳排序和图谱覆盖留出选择空间。
        inputs = scoring_chunks(candidates) if hops else candidates
        ranked, applied, count = self._rerank(
            inputs,
            query=question,
            candidate_limit=candidate_limit,
            output_limit=candidate_limit,
        )
        semantic_ids = tuple(c.chunk_id for c in ranked) if applied else None
        hop_evidence: list[RetrievedChunk] = []
        if hops and budget:
            originals = {c.chunk_id: c for c in candidates}
            ranked = [replace(c, text=originals[c.chunk_id].text) for c in ranked]
            if self._ablation.enable_graph_score_fusion and any(
                chunk.graph_support > 0 for chunk in ranked
            ):
                ranked = graph_score_fusion(ranked, budget.graph_weight)
            if self._ablation.enable_hop_aware_reranking and applied and self._reranker:
                try:
                    hop_evidence = select_hop_evidence(
                        hops,
                        ranked,
                        self._reranker,
                        pool_size=budget.hop_candidates,
                        context_limit=self._context_top_k,
                        contextual=self._ablation.enable_contextual_reranking,
                    )
                    ranked = merge_candidates(hop_evidence, ranked)
                except ShopkeeperBrainError as error:
                    logger.warning("按跳精排失败，保留全局排序", error=str(error))

        if self._ablation.enable_graph_coverage and self._ablation.enable_graph_recall:
            ranked = graph_coverage_order(
                question,
                hops,
                ranked,
                limit=self._context_top_k,
                hop_evidence=tuple(hop_evidence),
            )
        if hops and self._ablation.enable_evidence_completion:
            selected = complete_context(ranked, self._context_top_k)
            ranked = merge_candidates(selected, ranked)
        if hops or applied or count:
            ranked = ranked[: self._rerank_output_top_k]
        if hops:
            ranked = [replace(c, rank=i) for i, c in enumerate(ranked, 1)]
        return _RankingPass(
            ordered=tuple(ranked),
            input_ids=tuple(c.chunk_id for c in candidates[:count]),
            semantic_ids=semantic_ids,
            applied=applied,
            completed=completed,
        )

    def _expand_missing_evidence(
        self,
        missing: tuple[EvidenceHop, ...],
        context: list[RetrievedChunk],
        recall: dict[RecallSource, list[RetrievedChunk]],
        budget: EvidenceBudget,
        scope: ProductScope | None,
    ) -> bool:
        requested = {source: budget.iteration_candidates for source in recall}
        changed = False
        for hop in missing:
            try:
                found = self._registry.retrieve_all(
                    bridge_query(hop, context),
                    requested,
                    tenant_id=self._tenant_id,
                    scope=scope,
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
            # 无需比较就能确定顺序。报告要区分「无需打分」和「模型打了高分」。
            return ordered[:output_limit], False, 0

        candidates = ordered[: candidate_limit or self._rerank_candidate_top_k]
        try:
            if self._ablation.enable_contextual_reranking:
                ranked = rerank_in_context(
                    self._reranker, query, candidates, top_k=output_limit
                )
            else:
                ranked = self._reranker.rerank(query, candidates, top_k=output_limit)
            return ranked, True, len(candidates)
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
