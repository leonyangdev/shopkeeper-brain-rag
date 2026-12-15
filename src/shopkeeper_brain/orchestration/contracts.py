"""编排层契约：节点向编排层索取能力的最小接口。

职责：定义「节点需要什么」—— 一次改写、一轮召回、一次排序、一次流式生成，
以及这些调用的返回值结构。

在分层中的位置：编排层 `orchestration/` 的抽象部分。只依赖 `core/` 的领域
模型，不认识任何能力层具体实现。`pipeline/rag.py` 与评测脚本通过实现本文件
的 `AgentServices` 协议把能力接进来。

设计要点：
- **为什么用 Protocol 而不是抽象基类**：`RAGPipeline` 已经是一个具体类，
  它的召回/排序逻辑要从阶段 5 的直线流程原样抽取，不能为了适配图而改成
  继承结构。结构化子类型（Protocol）让「只要方法签名对就能注入」，
  测试里写一个十行的假对象即可，不需要构造真实检索组件。
- **为什么返回值是专门的结果对象而不是裸列表**：图需要判断「这次召回用了
  多少跳预算」、评估节点需要知道「精排到底有没有生效」（未生效时分数是
  RRF 量纲，不能当 0~1 用）。把这些事实塞进多个函数返回值会让签名膨胀，
  收进一个不可变结果对象更清楚。
- **为什么耗时字段和结果放在一起**：每个节点要输出「输入 → 输出 + 耗时」
  的轨迹。耗时只能由执行方测量，事后无法补。
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.evidence import EvidenceHop
from shopkeeper_brain.core.product_scope import ProductScope
from shopkeeper_brain.core.retrieval import GraphPath, RetrievedChunk
from shopkeeper_brain.generation.generator import AnswerFinished, AnswerTextDelta


@dataclass(frozen=True)
class RewriteOutcome:
    """一次查询理解的结果。

    Args:
        query: 实际送去召回的查询文本。
        applied_rewrite: LLM 改写是否真正生效（开关关闭或实现缺失时为 False）。
        applied_hyde: HyDE 是否真正生效。
        llm_calls: 本次改写消耗的 LLM 调用次数。HyDE 也是一次调用，
            因此开启 HyDE 时该值为 2 —— 报告的「平均 LLM 调用次数」必须
            包含它，否则自修正的代价会被低估。
        elapsed_ms: 耗时（毫秒）。
        basis: 改写依据，`initial` 首轮、`retry` 自修正重试。日志据此区分
            「正常改写」与「因为上一轮不合格而重写」。
    """

    query: str
    applied_rewrite: bool = False
    applied_hyde: bool = False
    llm_calls: int = 0
    elapsed_ms: float = 0.0
    basis: str = "initial"


@dataclass(frozen=True)
class RecallOutcome:
    """一轮多路召回的原始结果。

    Args:
        results: 各召回来源的候选。保留分路结果而不是只留合并列表，
            因为调试页与评测都需要知道「这条来自稠密还是稀疏」。
        per_source_elapsed: 按注册顺序排列的（来源, 耗时）。顺序固定是为了
            让日志与前端画布稳定 —— 并行召回完成顺序不固定，直接按完成顺序
            输出会让同一份数据每次运行的展示顺序都不同。
        hops: 本轮识别出的子问题（多跳）。空元组表示不启用多跳策略。
        extra: 多跳带来的额外候选预算，排序阶段要用同一个数值，否则
            「动态 top-k」在召回与精排两处的口径会不一致。
        elapsed_ms: 本轮召回总耗时。
        scope: 首轮匹配的适用手册。迭代补查复用它，避免桥接实体导致串型号。
    """

    results: dict[RecallSource, tuple[RetrievedChunk, ...]] = field(
        default_factory=dict
    )
    per_source_elapsed: tuple[tuple[RecallSource, float], ...] = ()
    hops: tuple[EvidenceHop, ...] = ()
    extra: int = 0
    elapsed_ms: float = 0.0
    scope: ProductScope | None = None

    def count(self, source: RecallSource) -> int:
        """某一路的候选数，未启用该路时返回 0。"""
        return len(self.results.get(source, ()))


@dataclass(frozen=True)
class RankOutcome:
    """一轮融合、精排与上下文截断的结果。

    Args:
        fused: 融合后的候选（精排输入的上游）。
        ordered: 精排后的完整排序，未做 Prompt 截断。评测要看前 10/20 名，
            不能只拿到截断后的上下文。
        contexts: 真正送进 Prompt 的切片（已做图谱增强）。
        graph_context: 图谱关系链，用于答案解释。
        method: 融合实际走的方法（`single` / `rrf` / `interleave`）。
        rerank_applied: 精排是否真正生效。为 False 时 `ordered` 的分数是
            融合量纲，质量评估不能用它当 0~1 的置信度。
        rerank_candidates: 送进 cross-encoder 的候选数。
        rerank_input_ids: 证据补全后实际提交给精排的候选，顺序可能和融合榜不同。
        semantic_ids: 整题打分后的原始排序。未成功执行时为 None。
        covered_hops: 已覆盖的子问题数。
        iteration_queries: 证据缺口补查发出的查询数。
        completed_chunks: 证据补全新增的切片数。
        fusion_ms / rerank_ms / context_ms / augment_ms: 各阶段耗时，
            逐阶段打进节点轨迹，便于解释「重试一次为什么慢了几百毫秒」。
    """

    fused: tuple[RetrievedChunk, ...] = ()
    ordered: tuple[RetrievedChunk, ...] = ()
    contexts: tuple[RetrievedChunk, ...] = ()
    graph_context: tuple[GraphPath, ...] = ()
    method: str = "single"
    rerank_applied: bool = False
    rerank_candidates: int = 0
    covered_hops: int = 0
    iteration_queries: int = 0
    completed_chunks: int = 0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    context_ms: float = 0.0
    augment_ms: float = 0.0
    rerank_input_ids: tuple[str, ...] = ()
    semantic_ids: tuple[str, ...] | None = None

    @property
    def top_score(self) -> float:
        """首条上下文的分数，无上下文时为 0。"""
        return self.contexts[0].score if self.contexts else 0.0


# 生成阶段的流式事件联合：文本增量 + 结束帧。
GenerationEvent = AnswerTextDelta | AnswerFinished


class AgentServices(Protocol):
    """节点所需能力的集合。

    这四个方法的实现者可以是 `RAGPipeline`（生产），也可以是测试里的假对象。
    图只按契约调用，不关心背后是 Milvus、Neo4j 还是内存字典。
    """

    def rewrite(
        self,
        question: str,
        *,
        history: Sequence[dict[str, str]],
        hint: str,
        attempt: int,
    ) -> RewriteOutcome:
        """把问题改写成更适合检索的查询。

        Args:
            question: 用户原始问题。
            history: 多轮对话历史，供追问解析（如「那它的内存呢？」）。
            hint: 上一轮不合格的原因。首轮为空字符串。
            attempt: 当前轮次，从 1 开始。

        Returns:
            改写结果。实现必须在失败时回退到原始问题。
        """

    def recall(self, question: str, retrieval_query: str) -> RecallOutcome:
        """执行一轮多路召回。

        Args:
            question: 用户原始问题，用于识别多跳子问题。
            retrieval_query: 实际送进检索的查询文本。

        Returns:
            分路召回结果。
        """

    def rank(self, question: str, recall: RecallOutcome) -> RankOutcome:
        """融合、精排并构建上下文。

        Args:
            question: 用户原始问题（精排需要）。
            recall: 本轮召回结果。

        Returns:
            排序与上下文结果。
        """

    def stream_generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        *,
        trace_id: str,
    ) -> Iterator[GenerationEvent]:
        """流式生成答案。

        Args:
            question: 用户原始问题。
            contexts: 送进 Prompt 的切片。
            trace_id: 追踪 ID。

        Yields:
            若干文本增量与最后一个结束帧。
        """

    def generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        *,
        trace_id: str,
    ) -> Answer:
        """一次性生成答案（非流式入口使用）。

        Args:
            question: 用户原始问题。
            contexts: 送进 Prompt 的切片。
            trace_id: 追踪 ID。

        Returns:
            答案对象。
        """
