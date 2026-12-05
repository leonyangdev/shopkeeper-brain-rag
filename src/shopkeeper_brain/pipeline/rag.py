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

from dataclasses import dataclass, field, replace

from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import GraphPath, RetrievedChunk
from shopkeeper_brain.exceptions import ConfigError, ShopkeeperBrainError
from shopkeeper_brain.generation.generator import AnswerGenerator
from shopkeeper_brain.knowledge_graph.augmenter import GraphAugmenter
from shopkeeper_brain.retrieval.base import BaseRetriever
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
    recall_results: dict[RecallSource, tuple[RetrievedChunk, ...]] = field(
        default_factory=dict
    )
    ranked_chunk_ids: tuple[str, ...] = ()
    contexts: tuple[RetrievedChunk, ...] = ()
    graph_context: tuple[GraphPath, ...] = ()
    answer: Answer | None = None


class RAGPipeline:
    """检索生成流水线。"""

    def __init__(
        self,
        *,
        retrievers: dict[RecallSource, BaseRetriever],
        ablation: AblationConfig,
        augmenter: GraphAugmenter,
        generator: AnswerGenerator | None = None,
        top_k_by_source: dict[RecallSource, int] | None = None,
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
            top_k_by_source: 每路召回数量。未提供的来源使用 30。
            context_top_k: 送进 Prompt 的切片数量上限。
            tenant_id: 租户 ID。
        """
        self._registry = RetrieverRegistry(retrievers)
        self._ablation = ablation
        self._augmenter = augmenter
        self._generator = generator
        self._top_k_by_source = top_k_by_source or {}
        self._context_top_k = context_top_k
        self._tenant_id = tenant_id
        self._warn_unimplemented_switches(ablation)

    @staticmethod
    def _warn_unimplemented_switches(ablation: AblationConfig) -> None:
        """告警「开关开启但阶段 2 尚未实现」的配置。

        为什么不能静默忽略：评测报告会记录开关快照。若配置写着
        `enable_rerank=true`，实际却没做精排，指标就会被错误归因到精排上。
        显式告警迫使使用者要么关掉开关，要么等阶段 3 实现后再打开。
        """
        ignored: list[str] = []
        if ablation.enable_query_rewrite:
            ignored.append("enable_query_rewrite")
        if ablation.enable_hypothetical_document:
            ignored.append("enable_hypothetical_document")
        if ablation.enable_rerank:
            ignored.append("enable_rerank")
        if ablation.enable_self_correction:
            ignored.append("enable_self_correction")
        if ignored:
            logger.warning(
                "以下开关在阶段 2 尚未实现，本次被忽略",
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
        requested = self._requested_top_k()
        recall = self._registry.retrieve_all(
            question,
            requested,
            tenant_id=self._tenant_id,
        )

        ordered = self._order_contexts(recall)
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
    ) -> list[RetrievedChunk]:
        """把多路结果整理成一份候选列表。

        阶段 2 只有稠密一路，顺序即检索顺序。多路时先按路拼接：
        关掉融合的降级路径就是「各路按分数直接拼接」，不应报错。

        TODO(阶段 3): `enable_fusion=True` 时改为 RRF 融合，权重可配；
        当前多路且开启融合只是记录告警并使用拼接，因为 RRF 尚未实现。
        """
        if len(recall) > 1 and self._ablation.enable_fusion:
            logger.warning(
                "多路召回已开启，但阶段 2 尚未实现融合，暂按各路拼接",
                sources=[str(source) for source in recall],
            )
        return [chunk for items in recall.values() for chunk in items]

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
