"""指标看板聚合与路由的契约测试。

重点验证：时间轴顺序、百分比换算、未复核版本不算正确率、缺报告时的错误壳。
用临时目录构造最小报告，避免依赖真实评测产物。
"""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shopkeeper_brain.api.app import create_app
from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.evaluation.dashboard import build_dashboard
from shopkeeper_brain.evaluation.dataset import EXPECTED_DIMENSION_DISTRIBUTION
from shopkeeper_brain.exceptions import EvaluationError


def _report(recall_5: float, *, gaps: int = 0) -> dict:
    """构造一份结构完整的最小检索报告。"""
    return {
        "generated_at": "2026-12-06T00:00:00+00:00",
        "eval_set": "data/eval/retrieval_set.jsonl",
        "top_k": 20,
        "questions_scored": 67,
        "questions_skipped_no_gold": gaps,
        "annotation_gaps": [{"id": "q068"}] if gaps else [],
        "ablation_config": {"enable_dense_recall": True},
        "config_fingerprint": "abc12345",
        "pipeline_config": {"parser_strategy": "mineru", "chunk_size": 300},
        "metrics": {
            "overall": {
                "recall": {"1": recall_5 / 2, "3": recall_5 * 0.8, "5": recall_5},
                "mrr_at_k": 0.5,
                "hit_rate": {"5": 0.75},
                "complete_evidence": {"1": 0.2, "3": 0.4, "5": 0.55},
                "evaluated": 67,
            },
            "by_dimension": {
                "single_hop": {
                    "recall": {"1": 0.1, "3": 0.2, "5": 0.3},
                    "mrr_at_k": 0.25,
                    "hit_rate": {"5": 0.4},
                    "complete_evidence": {"1": 0.1, "3": 0.2, "5": 0.3},
                    "evaluated": 32,
                },
                "out_of_scope": {
                    "recall": {"1": 0.0, "3": 0.0, "5": 0.0},
                    "mrr_at_k": 0.0,
                    "hit_rate": {"5": 0.0},
                    "evaluated": 0,
                },
            },
        },
        "latency_ms": {"mean": 10.0, "p50": 9.0, "p95": 20.0, "max": 30.0},
    }


def _write_eval_dir(root: Path) -> Path:
    """写入两份检索报告与一份生成评测。"""
    reports = root / "reports"
    (reports / "phase5").mkdir(parents=True)
    (root / "generation").mkdir()
    (reports / "baseline_phase2.json").write_text(
        json.dumps(_report(0.4, gaps=1)), encoding="utf-8"
    )
    (reports / "phase5" / "D_rerank.json").write_text(
        json.dumps(_report(0.6)), encoding="utf-8"
    )
    (root / "generation" / "dev_v2.1.jsonl").write_text(
        "\n".join(
            json.dumps({"status": "answered", "judgement": "待复核"}) for _ in range(3)
        ),
        encoding="utf-8",
    )
    return root


def test_dashboard_orders_steps_and_scales_percentages(tmp_path: Path) -> None:
    """时间轴按配置顺序输出，百分比乘 100，缺失步骤直接跳过。"""
    dashboard = build_dashboard(_write_eval_dir(tmp_path))

    keys = [step["key"] for step in dashboard["steps"]]
    assert keys == ["v2_0", "D_rerank"]
    assert dashboard["steps"][0]["rebaseline"] is False
    assert dashboard["steps"][1]["recall"]["5"] == 60.0
    assert dashboard["steps"][1]["latency"]["p95"] == 20.0
    # 完整证据率同样在能力层换算成 0~100，前端不再重复乘 100。
    assert dashboard["steps"][1]["complete_evidence_5"] == 55.0
    assert (
        dashboard["steps"][1]["by_dimension"]["single_hop"]["complete_evidence_5"]
        == 30.0
    )
    assert dashboard["focus_key"] == "D_rerank"


def test_dashboard_marks_unreviewed_generation(tmp_path: Path) -> None:
    """全是「待复核」时 reviewed 必须为 False，前端据此隐藏正确率。"""
    dashboard = build_dashboard(_write_eval_dir(tmp_path))

    generation = dashboard["generation"][0]
    assert generation["refused"] == 0
    assert generation["reviewed"] is False


def test_dashboard_focus_requires_full_graph_ranking_report(tmp_path: Path) -> None:
    """只有全量归档才能替换 I，开发集和自修正分支均不可作为默认对照。"""
    root = _write_eval_dir(tmp_path)
    reports = root / "reports"
    for filename in (
        "phase5_evidence/I_hop_completion.json",
        "phase6/H_self_correction.json",
        "graph_ranking/K_dev.json",
    ):
        path = reports / filename
        path.parent.mkdir()
        path.write_text(json.dumps(_report(0.7)), encoding="utf-8")

    legacy = build_dashboard(root)
    assert legacy["focus_key"] == "I_hop_evidence"
    assert legacy["steps"][-1]["key"] == "J_self_correction"
    assert "黄金证据" not in legacy["steps"][-2]["notes"]

    report = _report(0.8)
    report["questions_scored"] = 68
    report["graph_gold_retention"] = {
        "overall": {"rerank_input_hits": 17, "rerank_input_lost_at_5": 4}
    }
    full = reports / "graph_ranking/K_all.json"
    report.update(split="dev", questions_total=20)
    full.write_text(json.dumps(report), encoding="utf-8")
    assert build_dashboard(root)["focus_key"] == "I_hop_evidence"

    # 即使 split 标为 all，也可能通过 --limit 或 --ids-file 只跑了部分题目。
    report.update(split="all", dimension_counts={"single_hop": 20})
    full.write_text(json.dumps(report), encoding="utf-8")
    assert build_dashboard(root)["focus_key"] == "I_hop_evidence"

    report.update(questions_total=80, dimension_counts=EXPECTED_DIMENSION_DISTRIBUTION)
    full.write_text(json.dumps(report), encoding="utf-8")
    dashboard = build_dashboard(root)
    assert dashboard["questions"] == 68
    assert dashboard["focus_key"] == "K_graph_ranking"
    assert [step["key"] for step in dashboard["steps"] if step["focus"]] == [
        "K_graph_ranking"
    ]
    assert "13 条进入最终前五，4 条未进入" in dashboard["steps"][-1]["notes"]

    full.unlink()
    assert build_dashboard(root)["focus_key"] == "I_hop_evidence"


def test_dimension_without_gold_keeps_only_count(tmp_path: Path) -> None:
    """out_of_scope 没有黄金 chunk，不能输出 0 分误导读者。"""
    dashboard = build_dashboard(_write_eval_dir(tmp_path))

    dimension = dashboard["steps"][1]["by_dimension"]["out_of_scope"]
    assert dimension == {"evaluated": 0}


def test_dashboard_raises_when_no_report(tmp_path: Path) -> None:
    """一份报告都没有时必须报错，而不是返回空图表。"""
    with pytest.raises(EvaluationError):
        build_dashboard(tmp_path)


def _ragas_report(tag: str, *, generated_at: str, faithfulness: float) -> dict:
    """构造一份最小 RAGAS 报告。"""
    return {
        "generated_at": generated_at,
        "tag": tag,
        "split": "dev",
        "change": "上下文条数 5 → 8",
        "questions_total": 20,
        "answered": 17,
        "refused": 3,
        "errors": 0,
        "metrics": {
            "faithfulness": {"mean": faithfulness, "scored": 17, "skipped": 3},
            "answer_relevancy": {"mean": 0.8, "scored": 17, "skipped": 3},
            "context_precision": {"mean": 0.7, "scored": 17, "skipped": 3},
            "context_recall": {"mean": 0.6, "scored": 17, "skipped": 3},
        },
        "by_dimension": {
            "single_hop": {
                "questions": 8,
                "metrics": {
                    "faithfulness": {"mean": 0.9, "scored": 8, "skipped": 0},
                },
            }
        },
        "refusal": {
            "rate": 0.15,
            "out_of_scope_rate": 1.0,
            "out_of_scope_questions": 3,
        },
        "latency_ms": {"mean": 1000.0, "p50": 900.0, "p95": 1500.0},
        "pipeline_config": {"context_top_k": 5, "system_prompt_sha1": "abc123"},
        "judge": {"model": "judge-model"},
        "config_fingerprint": "fp000001",
    }


def test_dashboard_builds_ragas_rounds(tmp_path: Path) -> None:
    """RAGAS 报告按时间排序，均值换算成百分比，并保留每轮改动说明。"""
    eval_dir = _write_eval_dir(tmp_path)
    phase7 = eval_dir / "reports" / "phase7"
    phase7.mkdir()
    # 故意让文件名顺序与时间顺序相反，验证排序依据是 generated_at。
    (phase7 / "b_round.json").write_text(
        json.dumps(
            _ragas_report(
                "round1", generated_at="2026-12-09T02:00:00+00:00", faithfulness=0.88
            )
        ),
        encoding="utf-8",
    )
    (phase7 / "a_round.json").write_text(
        json.dumps(
            _ragas_report(
                "round0", generated_at="2026-12-09T01:00:00+00:00", faithfulness=0.8
            )
        ),
        encoding="utf-8",
    )

    dashboard = build_dashboard(eval_dir)

    runs = dashboard["ragas"]
    assert [run["tag"] for run in runs] == ["round0", "round1"]
    assert runs[1]["metrics"]["faithfulness"] == {
        "mean": 88.0,
        "scored": 17,
        "skipped": 3,
    }
    assert runs[1]["refusal"]["out_of_scope_rate"] == 100.0
    assert runs[1]["by_dimension"]["single_hop"]["faithfulness"]["mean"] == 90.0
    assert runs[1]["change"] == "上下文条数 5 → 8"
    assert runs[1]["judge_model"] == "judge-model"


class _FakeContainer:
    """只暴露看板路由用到的配置。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def close(self) -> None:
        pass


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    eval_dir = _write_eval_dir(tmp_path)
    settings = get_settings().model_copy(update={"eval_dir": eval_dir})
    app = create_app(settings, container=_FakeContainer(settings))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_metrics_endpoint_returns_dashboard(client: TestClient) -> None:
    """接口返回统一壳与完整字段。"""
    response = client.get("/api/v1/metrics")

    assert response.status_code == 200
    body = response.json()
    assert body["code"] == "OK"
    assert [step["key"] for step in body["data"]["steps"]] == ["v2_0", "D_rerank"]
    # 阶段 7 落地后 RAGAS 不再作为计划项；没有规划阶段时列表为空。
    assert body["data"]["roadmap"] == []
    assert body["data"]["ragas"] == []


def test_metrics_endpoint_returns_404_when_dir_missing(tmp_path: Path) -> None:
    """评测目录不存在时给出 404 与可操作的提示。"""
    settings = get_settings().model_copy(update={"eval_dir": tmp_path / "nope"})
    app = create_app(settings, container=_FakeContainer(settings))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.get("/api/v1/metrics")

    assert response.status_code == 404
    assert response.json()["code"] == "METRICS_NOT_FOUND"
