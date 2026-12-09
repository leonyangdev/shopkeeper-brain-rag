"""评测报告构建。

职责：把指标、延迟与配置快照整理成稳定的 JSON 结构，并渲染控制台表格。

在分层中的位置：能力层 evaluation 的输出模块。

设计要点：
- **报告必须自带 `ablation_config` 与 `config_fingerprint`**：没有配置快照的
  指标无法归因。两次结果相差 3%，究竟是算法改动还是某个开关被打开了？
  没有快照就只能靠记忆，而记忆不可复现。
- **延迟与指标放在同一份报告里**：精排、多路召回都会提升指标，但也会增加
  延迟。只报收益不报代价，等于把「变慢」隐藏起来。后续阶段必须能一眼看到
  「指标涨了多少、延迟涨了多少」。
- **按维度输出而不是只给总分**：总分上升可能掩盖某个维度退化。
  PLAN §6.7 明确要求分层看，报告结构就必须先支持这件事。
"""

import json
import math
from datetime import UTC, datetime
from pathlib import Path

from shopkeeper_brain.core.ablation import AblationConfig, config_fingerprint
from shopkeeper_brain.core.agentic import AgenticConfig
from shopkeeper_brain.evaluation.dataset import EXPECTED_DIMENSION_DISTRIBUTION
from shopkeeper_brain.evaluation.retrieval_metrics import (
    QueryOutcome,
    aggregate_by_dimension,
    aggregate_metrics,
)


def percentile(values: list[float], ratio: float) -> float:
    """计算分位数。

    采用线性插值（与 numpy 默认行为一致的常用定义）。样本为空时返回 0，
    避免报告里出现 NaN —— NaN 无法序列化为标准 JSON。

    Args:
        values: 数值列表。
        ratio: 0~1 之间的分位比例，如 0.95。

    Returns:
        分位数值。
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * ratio
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def build_report(
    *,
    eval_set_path: Path,
    split: str,
    ablation: AblationConfig,
    agentic: AgenticConfig,
    outcomes: list[QueryOutcome],
    top_k: int,
    annotation_gaps: list[dict[str, str]] | None = None,
    pipeline_config: dict[str, object] | None = None,
) -> dict[str, object]:
    """构建指标报告。

    Args:
        eval_set_path: 评测集路径，写入报告便于追溯题目版本。
        split: 本次跑的划分（`all` / `dev` / `test`）。
        ablation: 本次运行的开关快照。
        agentic: 本次运行的自修正参数。重试次数与阈值会改变成本与指标，
            必须与开关一起写进快照与指纹。
        outcomes: 各题检索结果。
        top_k: 召回深度。
        annotation_gaps: 有证据但索引未覆盖、因此未计分的题目。
            必须写进报告，否则「少了几道题」会悄悄改变分母。
        pipeline_config: 解析/切片/图片增强等非消融配置快照。
            `config_fingerprint` 只覆盖消融开关，无法区分「换了切分策略」
            或「开启 MinerU」；不记录这些，两次报告就没法解释差异来源。

    Returns:
        可直接 JSON 序列化的报告字典。
    """
    overall = aggregate_metrics(outcomes)
    by_dimension = aggregate_by_dimension(outcomes)
    latencies = [outcome.latency_ms for outcome in outcomes if outcome.latency_ms > 0]
    dimension_counts = {dimension: 0 for dimension in EXPECTED_DIMENSION_DISTRIBUTION}
    for outcome in outcomes:
        dimension_counts[outcome.dimension] = (
            dimension_counts.get(outcome.dimension, 0) + 1
        )

    # 图谱路的独立贡献无法从整体 Recall 中看出来：图谱可能只是重复召回了
    # 向量已命中的切片。单独统计「有多少题图谱路有结果、平均带回多少条
    # 关系链」，才能判断这一路的真实价值。
    graph_outcomes = [outcome for outcome in outcomes if outcome.graph_candidates > 0]
    graph_paths_total = sum(outcome.graph_paths for outcome in outcomes)
    multi_hop = [
        outcome
        for outcome in outcomes
        if outcome.dimension == "multi_hop" and outcome.is_scored
    ]

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "eval_set": str(eval_set_path),
        "eval_set_version": eval_set_path.stem,
        "split": split,
        "top_k": top_k,
        "questions_total": len(outcomes),
        "questions_scored": overall.evaluated,
        "questions_skipped_no_gold": overall.skipped,
        "annotation_gaps": annotation_gaps or [],
        "dimension_counts": dimension_counts,
        "ablation_config": ablation.as_dict(),
        "agentic_config": agentic.as_dict(),
        "config_fingerprint": config_fingerprint(ablation, agentic),
        "pipeline_config": pipeline_config or {},
        "metrics": {
            "overall": overall.as_dict(),
            "by_dimension": {
                dimension: by_dimension.get(dimension, aggregate_metrics([])).as_dict()
                for dimension in EXPECTED_DIMENSION_DISTRIBUTION
                if dimension in by_dimension
            },
        },
        "latency_ms": {
            "mean": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            "p50": round(percentile(latencies, 0.50), 1),
            "p95": round(percentile(latencies, 0.95), 1),
            "max": round(max(latencies), 1) if latencies else 0.0,
        },
        "graph": {
            "questions_with_recall": len(graph_outcomes),
            "recall_rate": (
                round(len(graph_outcomes) / len(outcomes), 4) if outcomes else 0.0
            ),
            "mean_candidates": (
                round(
                    sum(outcome.graph_candidates for outcome in outcomes)
                    / len(outcomes),
                    2,
                )
                if outcomes
                else 0.0
            ),
            "paths_total": graph_paths_total,
        },
        "self_correction": _self_correction_section(outcomes),
        "multi_hop_evidence": {
            "complete_context_questions": sum(
                outcome.context_ids is not None
                and set(outcome.expected_chunk_ids).issubset(outcome.context_ids)
                for outcome in multi_hop
            ),
            "iteration_queries": sum(
                outcome.evidence_iteration_queries for outcome in outcomes
            ),
            "completed_chunks": sum(
                outcome.evidence_completed_chunks for outcome in outcomes
            ),
            "questions": [
                {
                    "id": outcome.question_id,
                    "required_hops": outcome.evidence_required_hops,
                    "covered_hops": outcome.evidence_covered_hops,
                    "iteration_queries": outcome.evidence_iteration_queries,
                    "completed_chunks": outcome.evidence_completed_chunks,
                    "context_chunk_ids": list(outcome.context_ids or ()),
                    "gold_ranks": {
                        stage: {
                            chunk_id: ranks.get(chunk_id)
                            for chunk_id in outcome.expected_chunk_ids
                        }
                        for stage, ids in (
                            ("graph", outcome.graph_chunk_ids),
                            ("fusion", outcome.fused_chunk_ids),
                            ("rerank_input", outcome.rerank_input_chunk_ids),
                            ("final", outcome.retrieved_chunk_ids),
                            ("context", outcome.context_ids or ()),
                        )
                        for ranks in (
                            {chunk_id: rank for rank, chunk_id in enumerate(ids, 1)},
                        )
                    },
                }
                for outcome in multi_hop
            ],
        },
    }


def _self_correction_section(outcomes: list[QueryOutcome]) -> dict[str, object]:
    """汇总自修正的收益与代价。

    为什么必须和指标放在同一份报告里：自修正会提升召回（多轮改写能纠正跑偏
    的查询），但代价是每多一轮就多一次 LLM 调用与一轮检索延迟。只报指标
    不报调用次数，等于把「变贵了」藏起来；而只报调用次数不报指标，
    又无法判断这笔钱花得值不值。

    阶段 5 的报告里这一节全部为 0 —— 那些题没有走自修正，`attempts` 恒为 1、
    `llm_calls` 恒为 0。这是刻意的：字段存在但为零，才能让看板把 G 与 H
    放在同一张表里比较。

    Args:
        outcomes: 各题检索结果。

    Returns:
        可直接 JSON 序列化的统计。
    """
    total = len(outcomes)
    if not total:
        return {
            "questions": 0,
            "mean_llm_calls": 0.0,
            "mean_attempts": 0.0,
            "retried_questions": 0,
            "refused_questions": 0,
            "refused_rate": 0.0,
        }
    return {
        "questions": total,
        "mean_llm_calls": round(
            sum(outcome.llm_calls for outcome in outcomes) / total, 2
        ),
        "mean_attempts": round(
            sum(outcome.attempts for outcome in outcomes) / total, 2
        ),
        "retried_questions": sum(outcome.attempts > 1 for outcome in outcomes),
        "refused_questions": sum(outcome.refused for outcome in outcomes),
        "refused_rate": round(sum(outcome.refused for outcome in outcomes) / total, 4),
    }


def write_report(path: Path, report: dict[str, object]) -> None:
    """把报告写入 JSON 文件。

    Args:
        path: 输出路径。父目录不存在时自动创建。
        report: 报告字典。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def format_console_table(report: dict[str, object]) -> str:
    """把报告渲染成控制台可读的指标表。

    列宽固定、指标按 PLAN 顺序排列，便于粘贴进文档做阶段对比。

    Args:
        report: `build_report` 的返回值。

    Returns:
        多行文本。
    """
    lines: list[str] = []
    lines.append(
        f"评测集: {report['eval_set']}  划分: {report['split']}  "
        f"题数: {report['questions_total']}  配置指纹: {report['config_fingerprint']}"
    )
    lines.append(
        "维度            题数   Recall@1  Recall@3  Recall@5  MRR@10  HitRate@5"
    )
    lines.append("-" * 78)

    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    by_dimension = metrics["by_dimension"]
    assert isinstance(by_dimension, dict)
    totals = report["dimension_counts"]
    assert isinstance(totals, dict)

    for dimension, bundle in by_dimension.items():
        if not isinstance(bundle, dict):
            continue
        if bundle.get("evaluated", 0) == 0:
            # out_of_scope 没有黄金 chunk，检索指标无定义。打印 0 会被误读成
            # 「召回为 0」，用短横线明确表示「不适用」。
            lines.append(
                f"{dimension:<14}{totals.get(dimension, 0):>4}   "
                f"{'—':>8}  {'—':>8}  {'—':>8}  {'—':>6}  {'—':>9}"
            )
            continue
        recall = bundle["recall"]
        hit_rate = bundle["hit_rate"]
        assert isinstance(recall, dict)
        assert isinstance(hit_rate, dict)
        lines.append(
            f"{dimension:<14}{totals.get(dimension, 0):>4}   "
            f"{recall.get('1', 0):>8.4f}  {recall.get('3', 0):>8.4f}  "
            f"{recall.get('5', 0):>8.4f}  {bundle['mrr_at_k']:>6.4f}  "
            f"{hit_rate.get('5', 0):>9.4f}"
        )

    overall = metrics["overall"]
    assert isinstance(overall, dict)
    recall = overall["recall"]
    hit_rate = overall["hit_rate"]
    assert isinstance(recall, dict)
    assert isinstance(hit_rate, dict)
    lines.append("-" * 78)
    lines.append(
        f"{'整体':<14}{report['questions_scored']:>4}   "
        f"{recall.get('1', 0):>8.4f}  {recall.get('3', 0):>8.4f}  "
        f"{recall.get('5', 0):>8.4f}  {overall['mrr_at_k']:>6.4f}  "
        f"{hit_rate.get('5', 0):>9.4f}"
    )
    latency = report["latency_ms"]
    assert isinstance(latency, dict)
    lines.append(
        f"延迟：mean={latency['mean']}ms  p50={latency['p50']}ms  "
        f"p95={latency['p95']}ms  max={latency['max']}ms"
    )
    self_correction = report.get("self_correction") or {}
    assert isinstance(self_correction, dict)
    if self_correction.get("mean_attempts", 1) > 1 or self_correction.get(
        "mean_llm_calls"
    ):
        # 只在真的走了自修正时打印：阶段 5 的报告全为零，打印一行 0 会让人
        # 误以为「自修正跑了但没重试」。
        lines.append(
            f"自修正：平均 LLM 调用 {self_correction['mean_llm_calls']} 次  "
            f"平均检索轮次 {self_correction['mean_attempts']}  "
            f"重试题数 {self_correction['retried_questions']}  "
            f"拒答率 {self_correction['refused_rate']}"
        )
    gaps = report.get("annotation_gaps") or []
    assert isinstance(gaps, list)
    if gaps:
        lines.append(
            "索引覆盖缺口（未计分）：" + ", ".join(str(gap.get("id")) for gap in gaps)
        )
    return "\n".join(lines)
