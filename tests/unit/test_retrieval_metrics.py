"""检索指标的单元测试。

覆盖重点：单题公式、空黄金 chunk 的跳过逻辑、按维度聚合。
这些公式是阶段 3 起所有「指标提升」结论的度量尺，必须先用已知答案验证。
"""

import pytest

from shopkeeper_brain.evaluation.retrieval_metrics import (
    QueryOutcome,
    aggregate_by_dimension,
    aggregate_metrics,
    hit_rate_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_counts_expected_hits() -> None:
    """Recall@k = 命中黄金 chunk 数 / 黄金 chunk 总数。"""
    retrieved = ("a", "b", "c")
    expected = ("a", "c", "d")
    assert recall_at_k(retrieved, expected, 1) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, expected, 2) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, expected, 3) == pytest.approx(2 / 3)


def test_hit_rate_is_binary() -> None:
    """HitRate 只关心是否至少命中一个。"""
    assert hit_rate_at_k(("x", "a"), ("a", "b"), 1) == 0.0
    assert hit_rate_at_k(("x", "a"), ("a", "b"), 2) == 1.0


def test_reciprocal_rank_uses_first_hit() -> None:
    """MRR 只看第一个正确结果的名次。"""
    assert reciprocal_rank(("x", "y", "a"), ("a",), 10) == pytest.approx(1 / 3)
    assert reciprocal_rank(("x", "y"), ("a",), 10) == 0.0
    # 超出截断名次的结果不计分
    assert reciprocal_rank(("x", "a"), ("a",), 1) == 0.0


def test_aggregate_skips_questions_without_gold_chunks() -> None:
    """没有黄金 chunk 的题（out_of_scope）不能进入分母。"""
    outcomes = [
        QueryOutcome("q1", "single_hop", ("a",), ("a",), latency_ms=10),
        QueryOutcome("q2", "single_hop", ("x",), ("b",), latency_ms=20),
        QueryOutcome("q3", "out_of_scope", (), (), latency_ms=30),
    ]
    bundle = aggregate_metrics(outcomes)
    assert bundle.evaluated == 2
    assert bundle.skipped == 1
    assert bundle.recall_at_k[1] == pytest.approx(0.5)
    assert bundle.mrr_at_k == pytest.approx(0.5)
    assert bundle.hit_rate_at_k[5] == pytest.approx(0.5)


def test_aggregate_by_dimension_separates_metrics() -> None:
    """按维度拆解后，单维度退化不会被总分掩盖。"""
    outcomes = [
        QueryOutcome("q1", "single_hop", ("a",), ("a",)),
        QueryOutcome("q2", "multi_hop", ("x",), ("b",)),
    ]
    by_dimension = aggregate_by_dimension(outcomes)
    assert by_dimension["single_hop"].recall_at_k[1] == 1.0
    assert by_dimension["multi_hop"].recall_at_k[1] == 0.0
