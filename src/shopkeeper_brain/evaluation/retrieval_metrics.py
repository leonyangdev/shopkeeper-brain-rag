"""检索指标：Recall@k / HitRate@k / MRR。

职责：用黄金 chunk 判定检索结果好坏，纯本地计算，不调用 LLM。

在分层中的位置：能力层 evaluation 的算法模块，被评测脚本调用。

设计要点：
- **为什么先算单题再取平均（macro）**：如果直接把所有题目的命中数除以
  黄金 chunk 总数（micro），黄金 chunk 多的题会主导结果。评测集里多跳题
  往往有 2~3 个黄金 chunk，单跳题只有 1 个，micro 会让「多跳题是否改善」
  被稀释。PLAN §6.6 的定义是「命中的黄金 chunk 数 / 黄金 chunk 总数」，
  逐题计算后对题目取平均，指标才与题数分布对齐。
- **为什么 `out_of_scope` 不计入检索指标**：这类题没有黄金 chunk，
  分母为 0。强行计入要么除零，要么按「命中 0 个」处理，都会拉低召回，
  但它衡量的是拒答能力而不是检索能力。
- **为什么 MRR 只看到第 10 名**：用户通常不会翻到第 20 条结果。
  MRR@10 更能反映「第一个正确结果出现得多早」，与体感一致。
"""

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class QueryOutcome:
    """一道题的检索结果，用于计算指标。

    Args:
        question_id: 题号。
        dimension: 维度标签。
        retrieved_chunk_ids: 按相关性降序的召回 chunk ID。
        expected_chunk_ids: 黄金 chunk ID。为空表示该题不参与检索指标。
        latency_ms: 该题检索耗时（毫秒）。
        graph_candidates: 图谱一路召回的候选数。0 表示本路无命中或未启用。
        graph_paths: 图谱一路带回的关系链条数，用于评估图谱是否真的提供了
            可解释的多跳信息，而不只是碰巧命中了向量也能召回的内容。
        vector_chunk_ids: 稠密和稀疏两路候选的并集，用于分辨图路独有的命中。
        semantic_chunk_ids: 整题精排的原始顺序，尚未经过按跳排序或证据选择。
            未记录或模型未成功执行时为 None，避免将缺失数据当作零命中。
    """

    question_id: str
    dimension: str
    retrieved_chunk_ids: tuple[str, ...]
    expected_chunk_ids: tuple[str, ...]
    latency_ms: float = 0.0
    graph_candidates: int = 0
    graph_paths: int = 0
    graph_chunk_ids: tuple[str, ...] = ()
    fused_chunk_ids: tuple[str, ...] = ()
    rerank_input_chunk_ids: tuple[str, ...] = ()
    context_ids: tuple[str, ...] | None = None
    evidence_iteration_queries: int = 0
    evidence_completed_chunks: int = 0
    evidence_required_hops: int = 0
    evidence_covered_hops: int = 0
    # ── 自修正（阶段 6） ──
    # 这三个字段只在启用自修正时有意义，但必须与指标写在同一份报告里：
    # 「指标涨了多少」和「多花了几次 LLM 调用、多检索了几轮」要能并列比较，
    # 否则无法判断这个提升值不值得上线。
    llm_calls: int = 0
    attempts: int = 1
    refused: bool = False
    context_quality: float = 0.0
    vector_chunk_ids: tuple[str, ...] | None = None
    semantic_chunk_ids: tuple[str, ...] | None = None
    # 这两个字段仅在出分阶段比较。题目的黄金文档不能参与检索范围的推导。
    scoped_doc_ids: tuple[str, ...] = ()
    expected_doc_ids: tuple[str, ...] = ()

    @property
    def is_scored(self) -> bool:
        """是否有黄金 chunk 可用于判定。"""
        return bool(self.expected_chunk_ids)


@dataclass(frozen=True)
class MetricBundle:
    """一道题或一组题的指标集合。

    Args:
        recall_at_k: k → 平均 Recall。
        mrr_at_k: 平均 MRR。
        hit_rate_at_k: k → 平均 HitRate。
        complete_evidence_at_k: 前 k 条覆盖全部黄金切片的题目比例。
        mrr_k: MRR 的截断名次。
        hit_k: HitRate 的截断名次。
        evaluated: 参与计算的题数。
        skipped: 因没有黄金 chunk 而跳过的题数。
    """

    recall_at_k: dict[int, float]
    mrr_at_k: float
    hit_rate_at_k: dict[int, float]
    complete_evidence_at_k: dict[int, float]
    mrr_k: int
    hit_k: int
    evaluated: int
    skipped: int

    def as_dict(self) -> dict[str, object]:
        """转换成可直接写入 JSON 报告的结构。"""
        return {
            "recall": {str(k): round(v, 4) for k, v in self.recall_at_k.items()},
            "mrr_at_k": round(self.mrr_at_k, 4),
            "mrr_k": self.mrr_k,
            "hit_rate": {str(k): round(v, 4) for k, v in self.hit_rate_at_k.items()},
            "complete_evidence": {
                str(k): round(v, 4) for k, v in self.complete_evidence_at_k.items()
            },
            "hit_k": self.hit_k,
            "evaluated": self.evaluated,
            "skipped": self.skipped,
        }


def recall_at_k(
    retrieved_ids: tuple[str, ...],
    expected_ids: tuple[str, ...],
    k: int,
) -> float:
    """单题 Recall@k。

    Args:
        retrieved_ids: 按相关性降序的召回结果。
        expected_ids: 黄金 chunk ID。
        k: 截断名次。

    Returns:
        命中的黄金 chunk 数 / 黄金 chunk 总数。没有黄金 chunk 时返回 0，
        调用方应先通过 `QueryOutcome.is_scored` 过滤。
    """
    if not expected_ids or k <= 0:
        return 0.0
    expected = set(expected_ids)
    hits = expected & set(retrieved_ids[:k])
    return len(hits) / len(expected)


def hit_rate_at_k(
    retrieved_ids: tuple[str, ...],
    expected_ids: tuple[str, ...],
    k: int,
) -> float:
    """单题 HitRate@k：是否至少命中一个黄金 chunk。"""
    if not expected_ids or k <= 0:
        return 0.0
    return 1.0 if set(expected_ids) & set(retrieved_ids[:k]) else 0.0


def reciprocal_rank(
    retrieved_ids: tuple[str, ...],
    expected_ids: tuple[str, ...],
    k: int,
) -> float:
    """单题倒数排名：第一个黄金 chunk 的名次取倒数。

    Args:
        retrieved_ids: 按相关性降序的召回结果。
        expected_ids: 黄金 chunk ID。
        k: 只看前 k 名。

    Returns:
        第一个命中出现在第 r 名时为 1/r；前 k 名都没命中返回 0。
    """
    if not expected_ids or k <= 0:
        return 0.0
    expected = set(expected_ids)
    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in expected:
            return 1.0 / rank
    return 0.0


def aggregate_metrics(
    outcomes: list[QueryOutcome],
    *,
    ks: tuple[int, ...] = (1, 3, 5),
    mrr_k: int = 10,
    hit_k: int = 5,
) -> MetricBundle:
    """对一组题计算平均指标。

    Args:
        outcomes: 各题的检索结果。允许混合参与/不参与的题。
        ks: Recall@k 的 k 值列表。
        mrr_k: MRR 截断名次。
        hit_k: HitRate 截断名次。

    Returns:
        指标集合。没有可计算的题时所有指标为 0，`evaluated` 为 0。
    """
    scored = [outcome for outcome in outcomes if outcome.is_scored]
    skipped = len(outcomes) - len(scored)
    if not scored:
        return MetricBundle(
            recall_at_k={k: 0.0 for k in ks},
            mrr_at_k=0.0,
            hit_rate_at_k={hit_k: 0.0},
            complete_evidence_at_k={k: 0.0 for k in ks},
            mrr_k=mrr_k,
            hit_k=hit_k,
            evaluated=0,
            skipped=skipped,
        )

    return MetricBundle(
        recall_at_k={
            k: mean(
                recall_at_k(o.retrieved_chunk_ids, o.expected_chunk_ids, k)
                for o in scored
            )
            for k in ks
        },
        mrr_at_k=mean(
            reciprocal_rank(o.retrieved_chunk_ids, o.expected_chunk_ids, mrr_k)
            for o in scored
        ),
        hit_rate_at_k={
            hit_k: mean(
                hit_rate_at_k(o.retrieved_chunk_ids, o.expected_chunk_ids, hit_k)
                for o in scored
            )
        },
        complete_evidence_at_k={
            k: mean(
                set(o.expected_chunk_ids).issubset(o.retrieved_chunk_ids[:k])
                for o in scored
            )
            for k in ks
        },
        mrr_k=mrr_k,
        hit_k=hit_k,
        evaluated=len(scored),
        skipped=skipped,
    )


def aggregate_by_dimension(
    outcomes: list[QueryOutcome],
    *,
    ks: tuple[int, ...] = (1, 3, 5),
    mrr_k: int = 10,
    hit_k: int = 5,
) -> dict[str, MetricBundle]:
    """按维度分别计算指标。

    返回的字典只包含实际出现的维度。报告层会再按固定维度顺序补齐，
    让「某维度没有题」这种情况可见，而不是静默消失。
    """
    grouped: dict[str, list[QueryOutcome]] = defaultdict(list)
    for outcome in outcomes:
        grouped[outcome.dimension].append(outcome)
    return {
        dimension: aggregate_metrics(
            items,
            ks=ks,
            mrr_k=mrr_k,
            hit_k=hit_k,
        )
        for dimension, items in sorted(grouped.items())
    }
