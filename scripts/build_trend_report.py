"""生成跨版本 RAG 检索指标趋势数据。

职责：把 v2.0、v2.1 与阶段 3 的 A~F 报告汇总成一份可直接绘图的
CSV / JSON，避免每次画图都手工抄指标。

在分层中的位置：评测报告后处理脚本，不参与检索链路。

用法：
    # 读取默认报告目录，输出到 data/eval/reports/phase3/trend.{csv,json}
    uv run python scripts/build_trend_report.py
    # 指定报告根目录与输出目录
    uv run python scripts/build_trend_report.py \
        --report-dir data/eval/reports \
        --output-dir data/eval/reports/phase3

为什么历史指标写在脚本里而不是解析 Markdown：
`v2.1_vs_v2.0_comparison.md` 是人类报告，表格列名可能随写作调整；
从 JSON 读取 v2.0/v2.1 的指标是稳定的。只有「历史版本标签」这类
展示信息写死，并注明来源，避免脚本依赖自然语言格式。
"""

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.utils.logging import configure_logging, get_logger, new_trace_id

logger = get_logger(__name__)

# 阶段 3 的 A~F 报告文件与展示名。顺序即趋势图上的顺序。
PHASE3_STEPS: tuple[tuple[str, str, str, str], ...] = (
    (
        "A_dense_baseline",
        "A = 稠密基线",
        "dense-only",
        "重新基线：同一索引，CPU 查询嵌入 + ef=512（非技术增益）",
    ),
    (
        "B_sparse",
        "B = A + 稀疏召回",
        "dense+sparse, interleave",
        "阶段 3 消融（CPU 嵌入 + ef=512）",
    ),
    (
        "C_rrf",
        "C = B + RRF 融合",
        "dense+sparse, RRF",
        "阶段 3 消融（CPU 嵌入 + ef=512）",
    ),
    (
        "D_rerank",
        "D = C + 精排",
        "dense+sparse, RRF, rerank",
        "阶段 3 消融（CPU 嵌入 + ef=512）",
    ),
    (
        "E_query_rewrite",
        "E = D + 查询改写",
        "D + query rewrite",
        "阶段 3 消融（CPU 嵌入 + ef=512）",
    ),
    (
        "F_hyde",
        "F = D + HyDE",
        "D + HyDE",
        "阶段 3 消融（CPU 嵌入 + ef=512）",
    ),
)

# 历史版本报告。label 与 notes 是展示信息，指标本身从 JSON 读取。
HISTORICAL_STEPS: tuple[tuple[str, str, str], ...] = (
    (
        "baseline_phase2.json",
        "v2.0 · PyMuPDF + recursive",
        "历史基线：MPS 查询嵌入 + 默认 ef",
    ),
    (
        "v2.1_common67.json",
        "v2.1 · MinerU + best_practice",
        "历史基线：MPS 查询嵌入 + 默认 ef",
    ),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="生成 RAG 检索指标趋势数据")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="报告根目录，默认 EVAL_REPORT_DIR",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录，默认 EVAL_REPORT_DIR/phase3",
    )
    return parser.parse_args(argv)


def load_report(path: Path) -> dict[str, Any]:
    """读取并校验一份评测报告。"""
    if not path.exists():
        raise SystemExit(f"缺少报告文件：{path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    overall = report.get("metrics", {}).get("overall", {})
    if "recall" not in overall or "mrr_at_k" not in overall:
        raise SystemExit(f"报告缺少检索指标：{path}")
    return report


def build_step(
    *,
    key: str,
    label: str,
    config: str,
    report: dict[str, Any],
    source: str,
    notes: str,
) -> dict[str, Any]:
    """把一份报告压成趋势表的一行。"""
    overall = report["metrics"]["overall"]
    latency = report.get("latency_ms", {})
    pipeline_config = report.get("pipeline_config") or {}
    return {
        "key": key,
        "label": label,
        "config": config,
        "source": source,
        "notes": notes,
        "questions": overall.get("evaluated", 0),
        "split": report.get("split"),
        "recall_at_1": overall["recall"]["1"],
        "recall_at_3": overall["recall"]["3"],
        "recall_at_5": overall["recall"]["5"],
        "mrr_at_10": overall["mrr_at_k"],
        "hit_rate_at_5": overall["hit_rate"]["5"],
        "latency_mean_ms": latency.get("mean"),
        "latency_p95_ms": latency.get("p95"),
        "parser_strategy": pipeline_config.get("parser_strategy"),
        "chunk_strategy": pipeline_config.get("chunk_strategy"),
        "chunk_size": pipeline_config.get("chunk_size"),
        "ablation_config": report.get("ablation_config"),
        "config_fingerprint": report.get("config_fingerprint"),
    }


def write_csv(path: Path, steps: list[dict[str, Any]]) -> None:
    """写绘图友好的 CSV。百分比保留两位小数，便于直接画折线图。"""
    columns = [
        "step",
        "label",
        "config",
        "questions",
        "recall_at_1_pct",
        "recall_at_3_pct",
        "recall_at_5_pct",
        "mrr_at_10",
        "hit_rate_at_5_pct",
        "latency_mean_ms",
        "latency_p95_ms",
        "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for step in steps:
            writer.writerow(
                {
                    "step": step["key"],
                    "label": step["label"],
                    "config": step["config"],
                    "questions": step["questions"],
                    "recall_at_1_pct": round(step["recall_at_1"] * 100, 2),
                    "recall_at_3_pct": round(step["recall_at_3"] * 100, 2),
                    "recall_at_5_pct": round(step["recall_at_5"] * 100, 2),
                    "mrr_at_10": round(step["mrr_at_10"], 4),
                    "hit_rate_at_5_pct": round(step["hit_rate_at_5"] * 100, 2),
                    "latency_mean_ms": (
                        round(step["latency_mean_ms"], 1)
                        if step["latency_mean_ms"] is not None
                        else ""
                    ),
                    "latency_p95_ms": (
                        round(step["latency_p95_ms"], 1)
                        if step["latency_p95_ms"] is not None
                        else ""
                    ),
                    "notes": step["notes"],
                }
            )


def main(argv: list[str] | None = None) -> int:
    """入口。"""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    new_trace_id()
    args = parse_args(argv)

    report_dir = args.report_dir or settings.eval_report_dir
    output_dir = args.output_dir or (report_dir / "phase3")
    output_dir.mkdir(parents=True, exist_ok=True)

    steps: list[dict[str, Any]] = []
    for filename, label, notes in HISTORICAL_STEPS:
        path = report_dir / filename
        report = load_report(path)
        steps.append(
            build_step(
                key=Path(filename).stem,
                label=label,
                config="dense-only",
                report=report,
                source=str(path),
                notes=notes,
            )
        )

    for key, label, config, notes in PHASE3_STEPS:
        path = report_dir / "phase3" / f"{key}.json"
        report = load_report(path)
        steps.append(
            build_step(
                key=key,
                label=label,
                config=config,
                report=report,
                source=str(path),
                notes=notes,
            )
        )

    evaluated = {step["questions"] for step in steps}
    if len(evaluated) != 1:
        logger.warning(
            "各版本计分题数不一致，趋势不可直接比较",
            questions=sorted(evaluated),
        )

    csv_path = output_dir / "trend.csv"
    json_path = output_dir / "trend.json"
    write_csv(csv_path, steps)
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "questions_per_step": sorted(evaluated),
                "steps": steps,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info("趋势数据已生成", csv=str(csv_path), json=str(json_path))
    print(f"趋势 CSV：{csv_path}")
    print(f"趋势 JSON：{json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
