"""评测集校验与报告结构的单元测试。

覆盖重点：80 题分布校验、黄金标注缺失拦截、报告必须带配置快照。
这些性质保证「阶段 2 基线」不是一份无法归因的数字。
"""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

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
from shopkeeper_brain.pipeline.rag import RAGState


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
    retention = report["graph_gold_retention"]
    assert isinstance(retention, dict)
    assert retention["overall"]["graph_recall_macro"] == 0
    assert retention["overall"]["rerank_input_retention_at_5_micro"] is None
    assert "整体" in format_console_table(report)


def test_graph_gold_retention_tracks_the_same_evidence_per_question() -> None:
    """向量独有的黄金切片不能弥补图路损失，同一切片跨题命中要分开统计。"""
    outcomes = [
        QueryOutcome(
            "q1",
            "multi_hop",
            ("a", "vector", "x", "y", "z", "b"),
            ("a", "b", "c", "d", "vector"),
            graph_chunk_ids=("a", "a", "b", "c", "d", "x"),
            vector_chunk_ids=("b", "c", "vector"),
            scoped_doc_ids=("one", "two"),
            expected_doc_ids=("one", "three"),
            fused_chunk_ids=("a", "b", "vector", "c", "x"),
            rerank_input_chunk_ids=("a", "b", "vector", "x", "y", "z"),
            semantic_chunk_ids=("b", "vector", "x", "y", "z", "a"),
            context_ids=("a", "b", "vector", "x"),
        ),
        # 这题未经过精排，不能把它的命中计入精排留存率的分子。
        QueryOutcome(
            "q2",
            "single_hop",
            ("a",),
            ("a",),
            graph_chunk_ids=("a",),
            vector_chunk_ids=("a",),
            scoped_doc_ids=("one", "two"),
            expected_doc_ids=("two",),
            fused_chunk_ids=("a",),
            context_ids=("a",),
        ),
        QueryOutcome("q3", "out_of_scope", (), (), graph_chunk_ids=("a",)),
    ]
    report = build_report(
        eval_set_path=Path("example.jsonl"),
        split="dev",
        ablation=AblationConfig(enable_graph_recall=True),
        agentic=AgenticConfig(),
        outcomes=outcomes,
        top_k=20,
    )
    retention = report["graph_gold_retention"]
    assert isinstance(retention, dict)
    assert retention["overall"] == {
        "questions_scored": 2,
        "gold_chunks": 6,
        "graph_hits": 5,
        "graph_only_hits": 2,
        "graph_only_top_5_hits": 1,
        "graph_recall_macro": 0.9,
        "fused_hits": 4,
        "rerank_input_hits": 2,
        "semantic_top_5_hits": 1,
        "recovered_after_semantic_at_5": 1,
        "lost_after_semantic_at_5": 1,
        "top_5_hits": 2,
        "rerank_input_lost_at_5": 1,
        "rerank_input_retention_at_5_micro": 0.5,
        "context_hits": 3,
    }
    assert retention["multi_hop"]["graph_hits"] == 4
    assert retention["multi_hop"]["top_5_hits"] == 1
    assert retention["multi_hop"]["context_hits"] == 2
    assert report["product_scope"] == {
        "questions_scoped": 2,
        "questions_verifiable": 2,
        "questions_excluding_gold_docs": 1,
    }
    ranks = report["multi_hop_evidence"]["questions"][0]["gold_ranks"]
    assert ranks["semantic"]["a"] == 6
    assert ranks["final"]["a"] == 1


def test_graph_gold_retention_distinguishes_missing_data_from_zero() -> None:
    """只保存前三名或没有精排输入时，不能宣称图证据留存率为零。"""
    report = build_report(
        eval_set_path=Path("example.jsonl"),
        split="dev",
        ablation=AblationConfig(enable_graph_recall=True),
        agentic=AgenticConfig(),
        outcomes=[
            QueryOutcome(
                "q1",
                "single_hop",
                ("x",),
                ("a",),
                graph_chunk_ids=("a",),
                rerank_input_chunk_ids=("a",),
            ),
        ],
        top_k=3,
    )
    retention = report["graph_gold_retention"]
    assert isinstance(retention, dict)
    assert retention["overall"]["top_5_hits"] is None
    assert retention["overall"]["graph_only_hits"] is None
    assert retention["overall"]["semantic_top_5_hits"] is None
    assert retention["overall"]["recovered_after_semantic_at_5"] is None
    assert retention["overall"]["lost_after_semantic_at_5"] is None
    assert retention["overall"]["rerank_input_lost_at_5"] is None
    assert retention["overall"]["rerank_input_retention_at_5_micro"] is None
    assert retention["overall"]["context_hits"] is None
    assert retention["multi_hop"]["gold_chunks"] == 0
    assert retention["multi_hop"]["graph_recall_macro"] is None


def test_split_reports_reuse_one_retrieval_per_question(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """三个报告共享一次推理，防止为了出 test 分表再跑一遍测试集。"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts import eval_retrieval

    path = tmp_path / "synthetic.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": q.question_id,
                    "question": q.question,
                    "dimension": q.dimension,
                    "answerable": q.answerable,
                    "expected_chunk_ids": q.expected_chunk_ids,
                    "split": "dev" if index % 4 == 0 else "test",
                }
            )
            for index, q in enumerate(make_full_eval_set())
        ),
        encoding="utf-8",
    )
    pipeline = Mock(ablation=AblationConfig(), agentic=AgenticConfig())
    pipeline.retrieve.return_value = RAGState(trace_id="mock", question="")
    monkeypatch.setattr(eval_retrieval, "build_pipeline", lambda **_: pipeline)
    monkeypatch.setattr(eval_retrieval, "configure_logging", lambda *_: None)
    output = tmp_path / "frozen.json"
    args = [
        "--set",
        str(path),
        "--output",
        str(output),
        "--no-warmup",
        "--report-splits",
    ]
    for invalid in (
        ["--limit", "4"],
        ["--split", "dev"],
        ["--matrix"],
        ["--top-k", "0"],
    ):
        with pytest.raises(SystemExit):
            eval_retrieval.parse_args(args + invalid)
    assert eval_retrieval.main(args) == 0
    assert (
        pipeline.retrieve.call_count
        == len({call.args[0] for call in pipeline.retrieve.call_args_list})
        == 80
    )
    for suffix, split, total, scored in (
        (".json", "all", 80, 68),
        (".dev.json", "dev", 20, 17),
        (".test.json", "test", 60, 51),
    ):
        report = json.loads(output.with_suffix(suffix).read_text(encoding="utf-8"))
        assert report["split"] == split
        assert report["questions_total"] == total
        assert report["questions_scored"] == scored
        assert (
            report["pipeline_config"]["eval_set_sha256"]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )
        assert report["config_fingerprint"] == config_fingerprint(
            pipeline.ablation, pipeline.agentic
        )
