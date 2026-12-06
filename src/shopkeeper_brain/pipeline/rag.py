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

from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import GraphPath, RetrievedChunk
from shopkeeper_brain.exceptions import ConfigError, ShopkeeperBrainError
from shopkeeper_brain.generation.generator import (
    AnswerFinished,
    AnswerGenerator,
    AnswerTextDelta,
)
from shopkeeper_brain.knowledge_graph.augmenter import GraphAugmenter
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
        """
        self._registry = RetrieverRegistry(retrievers)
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

        Args:
            question: 用户问题。
            trace_id: 追踪 ID。省略时读取当前上下文。

        Returns:
            包含分路召回结果与截断后上下文的中间状态。

        Raises:
            ConfigError: 开关组合不自洽，或没有可执行的召回来源。
            RetrievalError: 所有召回来源均失败。
        """
        resolved_trace_id = trace_id or get_trace_id()
        self._ablation.ensure_valid()
        retrieval_query = self._understand_query(question)
        requested = self._requested_top_k()
        recall = self._registry.retrieve_all(
            retrieval_query,
            requested,
            tenant_id=self._tenant_id,
        )

        # 精排始终用原始问题：查询改写/HyDE 是召回辅助，不应改变「用户到底
        # 在问什么」这一相关性判断基准。用 HyDE 文本精排还会把模型自己编的
        # 内容当成评判标准，放大幻觉。
        ordered = self._order_contexts(recall, query=question)
        contexts = ordered[: self._context_top_k]
        augmented = self._augment(question, contexts)
        graph_context = tuple(
            path
            for chunk in augmented
            if chunk.graph_paths
            for path in chunk.graph_paths
        )
        logger.info(
            "检索完成",
            question_length=len(question),
            sources={str(source): len(items) for source, items in recall.items()},
            contexts=len(augmented),
            graph_paths=len(graph_context),
            trace_id=resolved_trace_id,
        )
        return RAGState(
            trace_id=resolved_trace_id,
            question=question,
            retrieval_query=retrieval_query,
            recall_results={source: tuple(items) for source, items in recall.items()},
            ranked_chunk_ids=tuple(chunk.chunk_id for chunk in ordered),
            contexts=tuple(augmented),
            graph_context=graph_context,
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
        state = self.retrieve(question, trace_id=trace_id)
        yield RetrievalCompleted(state=state)
        if self._generator is None:
            raise ConfigError("未注入 AnswerGenerator，无法执行生成步骤")
        yield from self._generator.stream_generate(
            question,
            list(state.contexts),
            trace_id=state.trace_id,
        )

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

    def _order_contexts(
        self,
        recall: dict[RecallSource, list[RetrievedChunk]],
        *,
        query: str,
    ) -> list[RetrievedChunk]:
        """把多路结果整理成一份候选列表，并按开关决定是否精排。

        单路时保持召回顺序。多路且关闭融合时走降级路径：按名次交错拼接
        （dense#1、sparse#1、dense#2、sparse#2……），并去重。

        为什么降级路径用「交错」而不是「按原始分数排序」：
        稠密余弦相似度通常在 0~1，而稀疏内积是词权重乘积和，可能到几十。
        直接按原始分数排序等于让稀疏一路独占前排，测出来的是「量纲差异」
        而不是「稀疏召回有没有用」。归一化分数排序又已经是一种融合，
        会让 C 组的 RRF 失去对照。交错拼接不引入任何分数假设，是最纯粹的
        「多路结果都在场，但还没做融合」基线。
        """
        if len(recall) <= 1:
            ordered = [chunk for items in recall.values() for chunk in items]
        elif self._ablation.enable_fusion and self._fusion is not None:
            ordered = self._fusion.fuse(recall, top_k=self._fusion_top_k)
        else:
            if self._ablation.enable_fusion:
                logger.warning(
                    "开关要求融合，但未注入融合实现，降级为按名次交错拼接",
                    sources=[str(source) for source in recall],
                )
            ordered = self._interleave_by_rank(recall)

        if not self._ablation.enable_rerank:
            return ordered
        if self._reranker is None:
            logger.warning("开关要求精排，但未注入精排实现，保持融合顺序")
            return ordered
        if len(ordered) <= 1:
            # 只有一条候选时重排没有意义，但精排模型的输出截断仍应生效，
            # 否则评测深度与生成上下文会随召回数量漂移。
            return ordered[: self._rerank_output_top_k]

        candidates = ordered[: self._rerank_candidate_top_k]
        try:
            return self._reranker.rerank(
                query,
                candidates,
                top_k=self._rerank_output_top_k,
            )
        except ShopkeeperBrainError as error:
            # 精排是增强而非依赖。模型加载失败或推理异常时，保留融合顺序
            # 仍然能作答；若在这里抛错，一个可选组件会拖垮整个问答链路。
            logger.warning(
                "精排失败，降级为融合顺序",
                error=str(error),
                candidates=len(candidates),
            )
            return candidates[: self._rerank_output_top_k]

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
