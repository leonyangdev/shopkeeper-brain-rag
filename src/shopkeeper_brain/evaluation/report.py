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
        可直接 JSON 序列化的报告字典。graph_gold_retention 分别汇总整体和
        多跳题的图谱黄金证据留存。缺少上下文记录、最终榜深度不足或分母为零
        时，无法确定的统计量为 None。空题集和没有图路命中均可安全汇总。
    """
    overall = aggregate_metrics(outcomes)
    by_dimension = aggregate_by_dimension(outcomes)
    latencies = [outcome.latency_ms for outcome in outcomes if outcome.latency_ms > 0]
    dimension_counts = {dimension: 0 for dimension in EXPECTED_DIMENSION_DISTRIBUTION}
    for outcome in outcomes:
        dimension_counts[outcome.dimension] = (
            dimension_counts.get(outcome.dimension, 0) + 1
        )

    # 图谱活跃度包括拒答题。黄金证据留存只看有标注的题，且可能与向量路重叠，
    # 因此图谱的独立增益仍需通过开关消融验证。
    graph_outcomes = [outcome for outcome in outcomes if outcome.graph_candidates > 0]
    graph_paths_total = sum(outcome.graph_paths for outcome in outcomes)
    scoped = [outcome for outcome in outcomes if outcome.scoped_doc_ids]
    verifiable = [o for o in scoped if o.is_scored and o.expected_doc_ids]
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
        "graph_gold_retention": {
            "overall": _graph_gold_retention(outcomes, top_k),
            "multi_hop": _graph_gold_retention(multi_hop, top_k),
        },
        "product_scope": {
            "questions_scoped": len(scoped),
            "questions_verifiable": len(verifiable),
            # 多手册题要求全部保留。仅命中其中一本也可能导致后续步骤找不齐。
            "questions_excluding_gold_docs": sum(
                not set(o.expected_doc_ids).issubset(o.scoped_doc_ids)
                for o in verifiable
            ),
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
                            ("semantic", outcome.semantic_chunk_ids or ()),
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


def _graph_gold_retention(
    outcomes: list[QueryOutcome], top_k: int
) -> dict[str, int | float | None]:
    """追踪同一批图谱黄金切片，定位它们在排序过程中从哪里流失。

    每题内按切片去重，跨题按「题目、切片」计数。图路 Recall 对题目取平均，
    精排留存率按切片合计，后者回答的是送去精排的图谱证据能保住多少条。
    最终榜还经过按跳排序等处理，不能把前五之外的损失全部归因于精排模型。
    """
    scored = [outcome for outcome in outcomes if outcome.is_scored]
    gold_chunks = graph_hits = fused_hits = rerank_input_hits = 0
    top_5_hits = context_hits = lost = 0
    graph_only_hits = graph_only_top_5 = 0
    semantic_hits = recovered = displaced = 0
    vectors_known = semantic_known = True
    recall_sum = 0.0
    for outcome in scored:
        gold = set(outcome.expected_chunk_ids)
        graph = gold.intersection(outcome.graph_chunk_ids)
        rerank_input = graph.intersection(outcome.rerank_input_chunk_ids)
        top_5 = graph.intersection(outcome.retrieved_chunk_ids[:5])
        # 图路命中与图路独有命中要分开。两个向量检索器均未找回时，
        # 才能说这条证据是图路补进候选池的，排序收益仍需另做消融。
        if outcome.vector_chunk_ids is not None:
            unique = graph.difference(outcome.vector_chunk_ids)
            graph_only_hits += len(unique)
            graph_only_top_5 += len(unique & top_5)
        elif graph:
            vectors_known = False
        # 只比较实际接受整题打分的候选。按题计算双向差集，才能识别
        # 「救回一条，又挤掉一条」的情况，即便两阶段的总数完全相同。
        if outcome.semantic_chunk_ids is not None:
            semantic = rerank_input.intersection(outcome.semantic_chunk_ids[:5])
            semantic_hits += len(semantic)
            recovered += len((rerank_input & top_5) - semantic)
            displaced += len(semantic - top_5)
        elif rerank_input:
            semantic_known = False
        gold_chunks += len(gold)
        graph_hits += len(graph)
        recall_sum += len(graph) / len(gold)
        fused_hits += len(graph.intersection(outcome.fused_chunk_ids))
        rerank_input_hits += len(rerank_input)
        top_5_hits += len(top_5)
        # 关闭精排时图证据也可能直接进入前五，不能用两阶段总数相减。
        lost += len(rerank_input - top_5)
        # 补全证据组可能改变实际送入生成器的内容，不能用最终榜前五代替。
        context_hits += len(graph.intersection(outcome.context_ids or ()))

    # 脚本按 top_k 截断最终榜。只保存了前三名时，无法判定第四、五名是否保留。
    semantic_known = semantic_known and rerank_input_hits > 0
    return {
        "questions_scored": len(scored),
        "gold_chunks": gold_chunks,
        "graph_hits": graph_hits,
        "graph_only_hits": graph_only_hits if vectors_known else None,
        "graph_only_top_5_hits": (
            graph_only_top_5 if vectors_known and top_k >= 5 else None
        ),
        "graph_recall_macro": round(recall_sum / len(scored), 4) if scored else None,
        "fused_hits": fused_hits,
        "rerank_input_hits": rerank_input_hits,
        "semantic_top_5_hits": semantic_hits if semantic_known else None,
        "recovered_after_semantic_at_5": (
            recovered if semantic_known and top_k >= 5 else None
        ),
        "lost_after_semantic_at_5": (
            displaced if semantic_known and top_k >= 5 else None
        ),
        "top_5_hits": top_5_hits if top_k >= 5 else None,
        "rerank_input_lost_at_5": lost if top_k >= 5 else None,
        "rerank_input_retention_at_5_micro": (
            round((rerank_input_hits - lost) / rerank_input_hits, 4)
            if top_k >= 5 and rerank_input_hits
            else None
        ),
        "context_hits": (
            context_hits if all(o.context_ids is not None for o in scored) else None
        ),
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


RAGAS_METRIC_LABELS: dict[str, str] = {
    "faithfulness": "忠实度",
    "answer_relevancy": "答案相关性",
    "context_precision": "上下文精确率",
    "context_recall": "上下文召回率",
}


def build_ragas_report(
    *,
    tag: str,
    split: str,
    eval_set_path: Path,
    ablation: AblationConfig,
    agentic: AgenticConfig,
    summary: dict[str, object],
    samples: list[dict[str, object]],
    judge: dict[str, object],
    pipeline_config: dict[str, object],
    change: str = "",
) -> dict[str, object]:
    """构建 RAGAS 生成质量报告。

    为什么不复用 `build_report`：检索报告的指标是「同一套公式算所有题」，
    而 RAGAS 的四个指标有各自的适用条件（拒答题不评忠实度、无参考答案
    不评上下文召回）。指标语义不同，报告结构就不能强行统一 —— 否则
    看板会把两套口径混进同一张趋势图。

    Args:
        tag: 本次运行的标签，如 `round0_dev`。看板按标签排序展示。
        split: 本次跑的划分（`dev` / `test` / `all`）。
        eval_set_path: 评测集路径，写入报告便于追溯题目版本。
        ablation: 开关快照。
        agentic: 自修正参数快照。
        summary: `ragas_runner.summarize_ragas` 的汇总结果。
        samples: 逐题明细，用于复盘哪道题拉低了指标。
        judge: 裁判模型与指标版本快照。
        pipeline_config: 检索与生成的非消融配置（上下文条数、Prompt 版本等）。
        change: 本轮相对上一轮改了什么。调优对比报告的核心就是这一句，
            没有它，两列数字的差异只能靠猜。

    Returns:
        可直接 JSON 序列化的报告字典。
    """
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "tag": tag,
        "split": split,
        "change": change,
        "eval_set": str(eval_set_path),
        "eval_set_version": eval_set_path.stem,
        "questions_total": summary.get("questions", 0),
        "answered": summary.get("answered", 0),
        "refused": summary.get("refused", 0),
        "errors": summary.get("errors", 0),
        "metrics": summary.get("metrics", {}),
        "by_dimension": summary.get("by_dimension", {}),
        "refusal": summary.get("refusal", {}),
        "latency_ms": summary.get("latency_ms", {}),
        "ablation_config": ablation.as_dict(),
        "agentic_config": agentic.as_dict(),
        "config_fingerprint": config_fingerprint(ablation, agentic),
        "pipeline_config": pipeline_config,
        "judge": judge,
        "samples": samples,
    }


def format_ragas_markdown(report: dict[str, object]) -> str:
    """把单轮 RAGAS 报告渲染成 Markdown。

    Args:
        report: `build_ragas_report` 的返回值。

    Returns:
        Markdown 文本。
    """
    lines: list[str] = []
    tag = str(report.get("tag", ""))
    lines.append(f"# RAGAS 生成质量评测 · {tag}")
    lines.append("")
    lines.append(f"- 评测集：`{report.get('eval_set')}`（{report.get('split')}）")
    lines.append(
        f"- 题数：{report.get('questions_total')}，作答 {report.get('answered')}，"
        f"拒答 {report.get('refused')}，调用失败 {report.get('errors')}"
    )
    if change := str(report.get("change", "")):
        lines.append(f"- 本轮改动：{change}")
    judge = report.get("judge") or {}
    if isinstance(judge, dict):
        lines.append(
            f"- 裁判模型：`{judge.get('model', '')}`（温度 {judge.get('temperature', 0)}，"
            f"seed {judge.get('seed', '')}）"
        )
    lines.append(f"- 配置指纹：`{report.get('config_fingerprint', '')}`")
    lines.append("")

    lines.append("## 四项指标")
    lines.append("")
    lines.append("| 指标 | 均值 | 计分题数 | 跳过 |")
    lines.append("|---|---:|---:|---:|")
    metrics = report.get("metrics") or {}
    assert isinstance(metrics, dict)
    for name, label in RAGAS_METRIC_LABELS.items():
        bundle = metrics.get(name) or {}
        if not isinstance(bundle, dict):
            continue
        lines.append(
            f"| {label}（{name}） | {float(bundle.get('mean', 0)):.4f} | "
            f"{bundle.get('scored', 0)} | {bundle.get('skipped', 0)} |"
        )
    lines.append("")

    refusal = report.get("refusal") or {}
    assert isinstance(refusal, dict)
    lines.append("## 拒答")
    lines.append("")
    lines.append(f"- 整体拒答率：{float(refusal.get('rate', 0)) * 100:.2f}%")
    lines.append(
        f"- `out_of_scope` 拒答率："
        f"{float(refusal.get('out_of_scope_rate', 0)) * 100:.2f}%"
        f"（{refusal.get('out_of_scope_questions', 0)} 题）"
    )
    lines.append("")

    by_dimension = report.get("by_dimension") or {}
    assert isinstance(by_dimension, dict)
    if by_dimension:
        lines.append("## 分维度")
        lines.append("")
        lines.append(
            "| 维度 | 题数 | 忠实度 | 答案相关性 | 上下文精确率 | 上下文召回率 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for dimension, bundle in by_dimension.items():
            if not isinstance(bundle, dict):
                continue
            dimension_metrics = bundle.get("metrics") or {}
            if not isinstance(dimension_metrics, dict):
                continue
            cells = []
            for name in RAGAS_METRIC_LABELS:
                item = dimension_metrics.get(name) or {}
                cells.append(
                    f"{float(item.get('mean', 0)):.4f}"
                    if isinstance(item, dict)
                    else "—"
                )
            lines.append(
                f"| {dimension} | {bundle.get('questions', 0)} | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("")

    lines.append("## 低分题（忠实度或答案相关性 < 0.6）")
    lines.append("")
    samples = report.get("samples") or []
    assert isinstance(samples, list)
    low = [
        sample
        for sample in samples
        if isinstance(sample, dict)
        and any(
            value is not None and value < 0.6
            for value in (
                (sample.get("scores") or {}).get("faithfulness"),
                (sample.get("scores") or {}).get("answer_relevancy"),
            )
        )
    ]
    if not low:
        lines.append("无。")
    else:
        lines.append("| 题号 | 维度 | 忠实度 | 答案相关性 | 拒答原因 |")
        lines.append("|---|---|---:|---:|---|")
        for sample in low:
            scores = sample.get("scores") or {}
            lines.append(
                f"| {sample.get('id')} | {sample.get('dimension')} | "
                f"{_score_text(scores.get('faithfulness'))} | "
                f"{_score_text(scores.get('answer_relevancy'))} | "
                f"{sample.get('refused_reason') or '—'} |"
            )
    lines.append("")
    return "\n".join(lines)


def format_ragas_comparison(reports: list[dict[str, object]]) -> str:
    """渲染多轮调优的对比表。

    为什么以「轮次」为列而不是行：调优的叙述顺序是「改了什么 → 指标怎么变」，
    指标横排能让读者一次看到每个指标在各轮之间的走势。每轮改动写在表格
    下方，避免宽表被备注撑爆。

    Args:
        reports: 按时间顺序排列的 RAGAS 报告。

    Returns:
        Markdown 文本。
    """
    lines: list[str] = ["# RAGAS 调优前后对比", ""]
    if not reports:
        lines.append("没有可对比的报告。")
        return "\n".join(lines)

    tags = [str(report.get("tag", "")) for report in reports]
    lines.append("| 指标 | " + " | ".join(tags) + " |")
    lines.append("|---" * (len(tags) + 1) + "|")

    for name, label in RAGAS_METRIC_LABELS.items():
        cells: list[str] = []
        for report in reports:
            metrics = report.get("metrics") or {}
            bundle = metrics.get(name) if isinstance(metrics, dict) else None
            cells.append(
                f"{float(bundle.get('mean', 0)):.4f}"
                if isinstance(bundle, dict)
                else "—"
            )
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    for key, label in (
        ("answered", "作答题数"),
        ("refused", "拒答题数"),
        ("errors", "调用失败"),
    ):
        lines.append(
            f"| {label} | "
            + " | ".join(str(report.get(key, 0)) for report in reports)
            + " |"
        )

    lines.append(
        "| out_of_scope 拒答率 | "
        + " | ".join(
            f"{float((report.get('refusal') or {}).get('out_of_scope_rate', 0)) * 100:.2f}%"
            for report in reports
        )
        + " |"
    )
    lines.append(
        "| P95 延迟 | "
        + " | ".join(
            f"{float((report.get('latency_ms') or {}).get('p95', 0)):.0f}ms"
            for report in reports
        )
        + " |"
    )
    lines.append(
        "| 配置指纹 | "
        + " | ".join(f"`{report.get('config_fingerprint', '')}`" for report in reports)
        + " |"
    )
    lines.append("")

    lines.append("## 每轮改动")
    lines.append("")
    for report in reports:
        lines.append(
            f"- **{report.get('tag')}**：{report.get('change') or '基线，无改动'}"
        )
    lines.append("")
    return "\n".join(lines)


def _score_text(value: object) -> str:
    """把可能为 `None` 的分数渲染成表格单元格。"""
    return f"{float(value):.4f}" if isinstance(value, int | float) else "—"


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
