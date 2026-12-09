"""评测集校验与报告结构的单元测试。

覆盖重点：80 题分布校验、黄金标注缺失拦截、报告必须带配置快照。
这些性质保证「阶段 2 基线」不是一份无法归因的数字。
"""

from pathlib import Path

import pytest

from shopkeeper_brain.core.ablation import AblationConfig, config_fingerprint
from shopkeeper_brain.core.agentic import AgenticConfig
from shopkeeper_brain.evaluation.dataset import (
    EXPECTED_DIMENSION_DISTRIBUTION,
    EvalQuestion,
    validate_eval_set,
)
from shopkeeper_brain.evaluation.report import (
    build_report,
    format_console_table,
    percentile,
)
from shopkeeper_brain.evaluation.retrieval_metrics import QueryOutcome
from shopkeeper_brain.exceptions import EvaluationError


def make_full_eval_set() -> list[EvalQuestion]:
    """构造符合 PLAN §6.2 分布的 80 题。"""
    questions: list[EvalQuestion] = []
    index = 0
    for dimension, count in EXPECTED_DIMENSION_DISTRIBUTION.items():
        for _ in range(count):
            index += 1
            is_out_of_scope = dimension == "out_of_scope"
            questions.append(
                EvalQuestion(
                    question_id=f"q{index:03d}",
                    question=f"问题 {index}",
                    dimension=dimension,
                    difficulty="easy",
                    answerable=not is_out_of_scope,
                    expected_doc_ids=() if is_out_of_scope else ("doc-1",),
                    expected_chunk_ids=() if is_out_of_scope else (f"c{index}",),
                )
            )
    return questions


def test_validate_accepts_full_distribution() -> None:
    """完整 80 题应通过校验。"""
    validate_eval_set(make_full_eval_set())


def test_validate_rejects_wrong_distribution() -> None:
    """少一道多选题就会让总分不可比，必须拦截。"""
    questions = make_full_eval_set()
    questions = [q for q in questions if q.question_id != "q033"]
    with pytest.raises(EvaluationError, match="维度分布"):
        validate_eval_set(questions)


def test_validate_rejects_answerable_question_without_gold() -> None:
    """可回答题没有黄金 chunk，说明 pooling 标注没做完。"""
    questions = make_full_eval_set()
    questions[0] = EvalQuestion(
        question_id=questions[0].question_id,
        question=questions[0].question,
        dimension=questions[0].dimension,
        difficulty=questions[0].difficulty,
        answerable=True,
        expected_doc_ids=("doc-1",),
        expected_chunk_ids=(),
    )
    with pytest.raises(EvaluationError, match="expected_chunk_ids"):
        validate_eval_set(questions)


def test_percentile_interpolates() -> None:
    """分位数用于延迟报告，空样本不能产生 NaN。"""
    assert percentile([], 0.95) == 0.0
    assert percentile([10.0], 0.95) == 10.0
    assert percentile([0.0, 10.0], 0.5) == pytest.approx(5.0)


def test_report_contains_config_snapshot_and_metrics() -> None:
    """报告必须同时包含指标、延迟与配置快照。"""
    ablation = AblationConfig(
        enable_query_rewrite=False,
        enable_sparse_recall=False,
        enable_fusion=False,
        enable_rerank=False,
    )
    outcomes = [
        QueryOutcome("q1", "single_hop", ("c1",), ("c1",), latency_ms=10),
        QueryOutcome("q2", "single_hop", ("x",), ("c2",), latency_ms=30),
        QueryOutcome("q3", "out_of_scope", (), (), latency_ms=20),
    ]
    agentic = AgenticConfig()
    report = build_report(
        eval_set_path=Path("data/eval/dataset_v1.jsonl"),
        split="all",
        ablation=ablation,
        agentic=agentic,
        outcomes=outcomes,
        top_k=20,
    )

    assert report["config_fingerprint"] == config_fingerprint(ablation, agentic)
    assert report["agentic_config"] == agentic.as_dict()
    assert report["ablation_config"] == ablation.as_dict()
    assert report["questions_total"] == 3
    assert report["questions_scored"] == 2
    assert report["questions_skipped_no_gold"] == 1
    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    overall = metrics["overall"]
    assert isinstance(overall, dict)
    assert overall["recall"]["1"] == pytest.approx(0.5)
    latency = report["latency_ms"]
    assert isinstance(latency, dict)
    assert latency["p95"] > 0
    assert "整体" in format_console_table(report)
