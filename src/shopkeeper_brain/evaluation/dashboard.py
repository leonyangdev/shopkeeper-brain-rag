"""指标看板的数据聚合。

职责：把 `data/eval/reports/` 下的各版本检索报告、`data/eval/generation/`
下的生成评测结果，整理成前端图表直接可用的结构。

在分层中的位置：能力层 evaluation 的读侧模块，只读评测产物、不跑评测。
API 层通过它取数，不在路由里拼文件路径与字段名。

设计要点：
- **时间轴顺序写在这里，而不是让前端猜**：哪个报告对应「加了稀疏召回」这类
  语义只有仓库维护者清楚，前端只负责画图。顺序一旦确定就不要随意调整，
  否则「第 3 步到第 4 步涨了多少」会跟着变。
- **A 稠密基线标记 `rebaseline`**：阶段 5 全量重灌后重新测量（2,592 切片、
  图谱 schema v2），与 v2.1 的差异包含语料重建，不是单纯的技术增益。
  前端需要在图上断开或标注，避免把口径变化误读成提升。
- **生成质量按「有无人审」区分**：v2.0 有人工判定可以算正确率，v2.1 全部
  「待复核」，只能看回答/拒答分布。把两者混成一个「准确率」会造假。
- **按 mtime 缓存**：看板会被反复刷新，报告只有几十 KB，但每次都重新解析
  没有意义；文件一变（重新跑评测）缓存自然失效。
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shopkeeper_brain.evaluation.dataset import EXPECTED_DIMENSION_DISTRIBUTION
from shopkeeper_brain.exceptions import EvaluationError
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 时间轴。顺序即展示顺序，前两项是版本基线，A 起是阶段 3~5 的消融，
# 全部取阶段 5 重灌后的报告，保证 A~G 之间同语料、同索引、可直接比较。
# `config` 只写人能一眼看懂的组合，完整开关在 `ablation` 字段里。
_STEPS: tuple[dict[str, Any], ...] = (
    {
        "key": "v2_0",
        "report": "baseline_phase2.json",
        "label": "v2.0 · PyMuPDF + recursive",
        "group": "version",
        "config": "dense-only",
        "notes": "历史基线：PyMuPDF 解析、recursive 500/80 切片、MPS 查询嵌入",
    },
    {
        "key": "v2_1",
        "report": "v2.1_common67.json",
        "label": "v2.1 · MinerU + best_practice",
        "group": "version",
        "config": "dense-only",
        "notes": "同时更换解析器与切片策略，衡量的是两变量合并效果",
    },
    {
        "key": "A_dense",
        "report": "phase5/A_dense_baseline.json",
        "label": "A · 稠密基线",
        "group": "ablation",
        "config": "dense-only",
        "notes": "全量重灌（45 文件 → 38 文档、2,592 切片）后的重基线，与 v2.1 的差异包含语料重建",
        "rebaseline": True,
    },
    {
        "key": "B_sparse",
        "report": "phase5/B_sparse.json",
        "label": "B · + 稀疏召回",
        "group": "ablation",
        "config": "dense + sparse（顺序拼接）",
        "notes": "加入 BGE-M3 稀疏向量，验证词面匹配的独立贡献",
    },
    {
        "key": "C_rrf",
        "report": "phase5/C_rrf.json",
        "label": "C · + RRF 融合",
        "group": "ablation",
        "config": "dense + sparse，RRF k=60",
        "notes": "用排名倒数融合替代分数拼接，规避两路分数量纲不同",
    },
    {
        "key": "D_rerank",
        "report": "phase5/D_rerank.json",
        "label": "D · + BGE 精排",
        "group": "ablation",
        "config": "RRF 候选 50 → 精排输出 20",
        "notes": "阶段 5 的对照基线，G 组只比它多图谱召回一项",
    },
    {
        "key": "E_query_rewrite",
        "report": "phase5/E_query_rewrite.json",
        "label": "E · D + 查询改写",
        "group": "ablation",
        "config": "D + LLM 查询改写",
        "notes": "从 D 分叉，验证型号消歧对精确型号题的影响",
    },
    {
        "key": "F_hyde",
        "report": "phase5/F_hyde.json",
        "label": "F · D + HyDE",
        "group": "ablation",
        "config": "D + 假设性文档",
        "notes": "从 D 分叉，与 E 互不叠加",
    },
    {
        "key": "G_graph",
        "report": "phase5/G_graph.json",
        "label": "G · D + 图谱召回",
        "group": "ablation",
        "config": "D + 图谱多跳召回（2 跳，top-20）",
        "notes": "单一变量：只比 D 多开图谱召回，衡量关系链的独立贡献",
    },
    {
        "key": "H_graph_provenance",
        "report": "phase5_evidence/H_provenance_baseline.json",
        "label": "H · 图谱原文出处基线",
        "group": "ablation",
        "config": "G + provenance 图谱策略",
        "notes": (
            "80 题；与 G 的差异包含图谱策略从 confidence 切到 provenance，"
            "还包含图谱证据回查，不能把 G→H 当作纯技术增益"
        ),
        "rebaseline": True,
    },
    {
        "key": "I_hop_evidence",
        "report": "phase5_evidence/I_hop_completion.json",
        "label": "I · + 多跳证据排序",
        "group": "ablation",
        "config": "H + 按跳精排 + 证据链补全",
        "notes": "I 在 H 基础上启用按跳精排和证据链补全，检验证据能否进入前五。",
        "focus": True,
    },
    {
        "key": "J_self_correction",
        "report": "phase6/H_self_correction.json",
        "label": "J · + 自修正回环",
        "group": "ablation",
        "config": "H + LangGraph 自修正（最多重试 2 次）",
        "notes": (
            "与 H 同用 provenance 图谱策略，仅开启自修正。"
            "同时关注平均 LLM 调用次数和 P95 延迟。"
        ),
    },
    {
        "key": "K_graph_ranking",
        "report": "graph_ranking/K_all.json",
        "label": "K · 型号约束与图证据精排",
        "group": "ablation",
        "config": "I + 限定适用手册 + 带语境精排 + 图谱证据覆盖",
        "notes": (
            "I 与 K 使用相同的上下文预算（Top 5）。两组差值反映组合效果，"
            "无法据此单独判断任一开关的贡献。"
        ),
        "focus": True,
    },
)

_GENERATION_FILES: tuple[tuple[str, str], ...] = (
    ("v2_0", "dev_phase2.jsonl"),
    ("v2_1", "dev_v2.1.jsonl"),
)

# 后续阶段占位。状态只写「计划中」，不预填任何指标 —— 没跑过就没有数字。
# 阶段 7 的 RAGAS 由 `phase7/` 下的报告单独汇总（见 `_build_ragas`），
# 不再作为计划项；阶段 8 是容器化与文档，不产生新指标。
_ROADMAP: tuple[dict[str, str], ...] = ()

_REVIEWED_JUDGEMENTS = {"正确", "部分正确", "错误", "拒答"}

# 拷贝报告时可能保留相同的修改时间，签名还要包含路径，避免误用旧组数据。
_cache: tuple[tuple[tuple[Path, int], ...], dict[str, Any]] | None = None


def build_dashboard(eval_dir: Path) -> dict[str, Any]:
    """汇总指标看板数据。

    Args:
        eval_dir: 评测目录（含 `reports/` 与 `generation/`）。

    Returns:
        可直接序列化的看板数据。

    Raises:
        EvaluationError: 一份报告都读不到，说明还没跑过评测。
    """
    report_dir = eval_dir / "reports"
    generation_dir = eval_dir / "generation"

    candidates = [report_dir / item["report"] for item in _STEPS]
    candidates += [generation_dir / name for _, name in _GENERATION_FILES]
    ragas_dir = report_dir / "phase7"
    if ragas_dir.is_dir():
        candidates += sorted(ragas_dir.glob("*.json"))
    signature = tuple(
        (path, path.stat().st_mtime_ns) for path in candidates if path.exists()
    )

    global _cache
    if _cache is not None and _cache[0] == signature:
        return _cache[1]

    steps: list[dict[str, Any]] = []
    for item in _STEPS:
        path = report_dir / item["report"]
        if not path.exists():
            continue
        report = _read_json(path)
        # K 的日常回归只跑开发集。即使有人把文件复制成 K_all.json，
        # 也要按内容验证它确实覆盖了五个维度，防止看板误报满分。
        if item["key"] == "K_graph_ranking" and (
            report.get("split") != "all"
            or report.get("dimension_counts") != EXPECTED_DIMENSION_DISTRIBUTION
            or report.get("questions_total")
            != sum(EXPECTED_DIMENSION_DISTRIBUTION.values())
        ):
            logger.warning("跳过非全量的图谱排序报告", path=str(path))
            continue
        steps.append(_to_step(item, report))

    if not steps:
        raise EvaluationError(
            f"没有找到任何评测报告：{report_dir}。"
            "先运行 scripts/eval_retrieval.py 生成报告。"
        )

    # 同时保留旧归档的聚焦标记。新报告缺失时自动退回 I，只有开发集结果
    # 的环境不应把它和全量报告并排，也不能让后续实验 J 抢占主对比位置。
    focus = next((step for step in reversed(steps) if step["focus"]), steps[-1])
    for step in steps:
        step["focus"] = step is focus
    dashboard = {
        "generated_at": datetime.now(UTC).isoformat(),
        "eval_set": focus["eval_set"],
        "questions": focus["questions"],
        "focus_key": focus["key"],
        "steps": steps,
        "generation": _build_generation(generation_dir),
        "ragas": _build_ragas(report_dir),
        "roadmap": [dict(item) for item in _ROADMAP],
    }
    _cache = (signature, dashboard)
    logger.info(
        "指标看板已聚合",
        steps=len(steps),
        generation=len(dashboard["generation"]),
        ragas=len(dashboard["ragas"]),
    )
    return dashboard


def _retention_note(report: dict[str, Any]) -> str:
    """只展示已记录的图谱证据，避免把旧报告的缺失统计解释成零损失。"""
    overall = (report.get("graph_gold_retention") or {}).get("overall") or {}
    inputs = overall.get("rerank_input_hits")
    lost = overall.get("rerank_input_lost_at_5")
    if not inputs or lost is None:
        return ""
    # 同一切片可能同时命中多路，无法将这批证据视作图谱独有贡献。
    note = (
        f"图谱召回且送入精排的 {inputs} 条黄金证据中，"
        f"{inputs - lost} 条进入最终前五，{lost} 条未进入。按题目与切片配对计数。"
    )
    recovered = overall.get("recovered_after_semantic_at_5")
    displaced = overall.get("lost_after_semantic_at_5")
    if recovered is not None and displaced is not None:
        note += f"与整题精排相比，后续排序救回 {recovered} 条，挤出 {displaced} 条。"
    return note


def _to_step(item: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """单份检索报告 → 时间轴节点。"""
    metrics = report.get("metrics") or {}
    overall = metrics.get("overall") or {}
    recall = overall.get("recall") or {}
    hit_rate = overall.get("hit_rate") or {}
    complete_evidence = overall.get("complete_evidence") or {}
    pipeline = report.get("pipeline_config") or {}

    by_dimension: dict[str, Any] = {}
    for dimension, bundle in (metrics.get("by_dimension") or {}).items():
        bundle = bundle or {}
        if not bundle.get("evaluated"):
            # out_of_scope 没有黄金 chunk，检索指标无定义；保留题数但不给数字。
            by_dimension[dimension] = {"evaluated": 0}
            continue
        complete = bundle.get("complete_evidence") or {}
        by_dimension[dimension] = {
            "evaluated": bundle.get("evaluated", 0),
            "recall_5": round(float((bundle.get("recall") or {}).get("5", 0)) * 100, 2),
            "recall_1": round(float((bundle.get("recall") or {}).get("1", 0)) * 100, 2),
            "mrr_at_10": round(float(bundle.get("mrr_at_k", 0)), 4),
            "hit_rate_5": round(
                float((bundle.get("hit_rate") or {}).get("5", 0)) * 100, 2
            ),
            # 旧报告没有这个指标，保留 None 让前端隐藏，而不是显示成 0。
            "complete_evidence_5": (
                round(float(complete.get("5", 0)) * 100, 2) if complete else None
            ),
        }

    return {
        "key": item["key"],
        "label": item["label"],
        "group": item["group"],
        "config": item["config"],
        "notes": item["notes"] + _retention_note(report),
        "rebaseline": bool(item.get("rebaseline", False)),
        "focus": bool(item.get("focus", False)),
        "questions": int(report.get("questions_scored", 0)),
        "skipped_no_gold": int(report.get("questions_skipped_no_gold", 0)),
        "eval_set": report.get("eval_set", ""),
        "generated_at": report.get("generated_at", ""),
        "config_fingerprint": report.get("config_fingerprint", ""),
        # 百分比统一在能力层换算：前端只负责画，避免两处各写一遍 ×100。
        "recall": {
            "1": round(float(recall.get("1", 0)) * 100, 2),
            "3": round(float(recall.get("3", 0)) * 100, 2),
            "5": round(float(recall.get("5", 0)) * 100, 2),
        },
        "mrr_at_10": round(float(overall.get("mrr_at_k", 0)), 4),
        "hit_rate_5": round(float(hit_rate.get("5", 0)) * 100, 2),
        "complete_evidence_5": (
            round(float(complete_evidence.get("5", 0)) * 100, 2)
            if complete_evidence
            else None
        ),
        "latency": {
            "mean": float((report.get("latency_ms") or {}).get("mean", 0)),
            "p50": float((report.get("latency_ms") or {}).get("p50", 0)),
            "p95": float((report.get("latency_ms") or {}).get("p95", 0)),
            "max": float((report.get("latency_ms") or {}).get("max", 0)),
        },
        # 自修正的代价。旧报告没有这一节，一律回 0，前端据此隐藏那一列。
        "self_correction": {
            "mean_llm_calls": float(
                (report.get("self_correction") or {}).get("mean_llm_calls", 0)
            ),
            "mean_attempts": float(
                (report.get("self_correction") or {}).get("mean_attempts", 0)
            ),
            "refused_rate": float(
                (report.get("self_correction") or {}).get("refused_rate", 0)
            ),
        },
        "by_dimension": by_dimension,
        "ablation": report.get("ablation_config") or {},
        # 旧报告没有 agentic_config，回空字典让前端隐藏这一节。
        "agentic": report.get("agentic_config") or {},
        "pipeline": {
            "parser": pipeline.get("parser_strategy") or "pymupdf",
            "chunk_strategy": pipeline.get("chunk_strategy") or "recursive",
            "chunk_size": pipeline.get("chunk_size") or 500,
            "chunk_overlap": pipeline.get("chunk_overlap") or 80,
            "embedding": pipeline.get("embedding_model") or "BAAI/bge-m3",
            "reranker": pipeline.get("reranker_model") or "",
            "rrf_k": pipeline.get("rrf_k", ""),
            "top_k": report.get("top_k", 20),
        },
        "annotation_gaps": report.get("annotation_gaps") or [],
    }


def _build_generation(generation_dir: Path) -> list[dict[str, Any]]:
    """两版生成评测 → 回答行为与（有则）人工判定分布。"""
    stats: list[dict[str, Any]] = []
    for key, file_name in _GENERATION_FILES:
        path = generation_dir / file_name
        if not path.exists():
            continue
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            continue
        answered = sum(1 for row in rows if row.get("status") == "answered")
        refused = sum(1 for row in rows if row.get("status") == "refused")
        judgements: dict[str, int] = {}
        for row in rows:
            judgement = str(row.get("judgement") or "").strip()
            if judgement:
                judgements[judgement] = judgements.get(judgement, 0) + 1
        latencies = [float(row.get("elapsed_ms") or 0) for row in rows]
        citations = [len(row.get("citations") or []) for row in rows]
        stats.append(
            {
                "key": key,
                "label": "v2.0" if key == "v2_0" else "v2.1",
                "total": len(rows),
                "answered": answered,
                "refused": refused,
                "refusal_rate": round(refused / len(rows) * 100, 2),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
                "avg_citations": round(sum(citations) / len(citations), 2),
                "judgements": judgements,
                # 全部「待复核」时不能算正确率，前端据此隐藏准确率卡片。
                "reviewed": any(j in _REVIEWED_JUDGEMENTS for j in judgements),
            }
        )
    return stats


_RAGAS_METRIC_NAMES: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


def _build_ragas(report_dir: Path) -> list[dict[str, Any]]:
    """阶段 7 的 RAGAS 报告 → 看板的逐轮数据。

    为什么单独成节而不并入 `steps`：检索指标是 0~1 的召回率，RAGAS 是
    答案质量分，两者量纲与含义都不同。混进同一条趋势线会让读者以为
    「Recall 涨了忠实度就跟着涨」，而事实并非如此。

    为什么按 `generated_at` 排序而不是文件名：调优轮次的命名由人决定
    （round0 / round1 / final），文件名排序不可靠；时间戳是客观顺序。
    """
    ragas_dir = report_dir / "phase7"
    if not ragas_dir.is_dir():
        return []

    runs: list[dict[str, Any]] = []
    for path in ragas_dir.glob("*.json"):
        report = _read_json(path)
        pipeline = report.get("pipeline_config") or {}
        judge = report.get("judge") or {}
        refusal = report.get("refusal") or {}
        latency = report.get("latency_ms") or {}
        by_dimension: dict[str, Any] = {}
        for dimension, bundle in (report.get("by_dimension") or {}).items():
            if not isinstance(bundle, dict):
                continue
            by_dimension[dimension] = _percent_metrics(bundle.get("metrics") or {})
        runs.append(
            {
                "key": str(report.get("tag", path.stem)),
                "tag": str(report.get("tag", path.stem)),
                "split": str(report.get("split", "")),
                "change": str(report.get("change", "")),
                "generated_at": str(report.get("generated_at", "")),
                "questions": int(report.get("questions_total", 0)),
                "answered": int(report.get("answered", 0)),
                "refused": int(report.get("refused", 0)),
                "errors": int(report.get("errors", 0)),
                "metrics": _percent_metrics(report.get("metrics") or {}),
                "by_dimension": by_dimension,
                "refusal": {
                    "rate": round(float(refusal.get("rate", 0)) * 100, 2),
                    "out_of_scope_rate": round(
                        float(refusal.get("out_of_scope_rate", 0)) * 100, 2
                    ),
                    "out_of_scope_questions": int(
                        refusal.get("out_of_scope_questions", 0)
                    ),
                },
                "latency_p95_ms": float(latency.get("p95", 0)),
                "judge_model": str(judge.get("model", "")),
                "config_fingerprint": str(report.get("config_fingerprint", "")),
                "context_top_k": int(pipeline.get("context_top_k", 0) or 0),
                "system_prompt_sha1": str(pipeline.get("system_prompt_sha1", "")),
            }
        )
    runs.sort(key=lambda item: item["generated_at"])
    return runs


def _percent_metrics(metrics: Any) -> dict[str, Any]:
    """把 0~1 的指标均值换算成 0~100。

    换算只在能力层做一次：前端若各自 ×100，两处口径迟早会不一致。
    """
    result: dict[str, Any] = {}
    if not isinstance(metrics, dict):
        return result
    for name in _RAGAS_METRIC_NAMES:
        bundle = metrics.get(name)
        if not isinstance(bundle, dict):
            continue
        result[name] = {
            "mean": round(float(bundle.get("mean", 0)) * 100, 2),
            "scored": int(bundle.get("scored", 0)),
            "skipped": int(bundle.get("skipped", 0)),
        }
    return result


def _read_json(path: Path) -> dict[str, Any]:
    """读取一份 JSON 报告。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvaluationError(f"读取评测报告失败：{path}：{error}") from error
