"""检索指标评测入口。

职责：对评测集逐题检索，计算 Recall@{1,3,5}、MRR@10、HitRate@5，
按维度拆解输出控制台表格并写入 JSON 报告。

在分层中的位置：脚本入口，同时充当组合根。

用法：
    # 全量评测：跑评测集全部题目，报告写到 EVAL_REPORT_DIR/retrieval_all_<指纹>.json
    uv run python scripts/eval_retrieval.py
    # 只跑 dev 20 题：调试用，可反复跑，不要求 80 题完整分布
    uv run python scripts/eval_retrieval.py --split dev
    # 冒烟：只跑前 5 题，先确认检索链路能跑通
    uv run python scripts/eval_retrieval.py --limit 5
    # 关掉阶段 2 尚未实现的精排开关，并把召回深度改为 10
    uv run python scripts/eval_retrieval.py --disable rerank --top-k 10
    # 指定报告路径，便于阶段对比时并排保存两份结果
    uv run python scripts/eval_retrieval.py --output data/eval/reports/baseline_phase2.json
    # 只评测指定题号（用于跨版本同题集对比）；每行一个题号，# 开头为注释
    uv run python scripts/eval_retrieval.py --ids-file data/eval/annotation/v2_scored_ids.txt
    # 跳过预热：首次模型加载会计入延迟，只有在乎冷启动耗时时才这样用
    uv run python scripts/eval_retrieval.py --no-warmup

设计要点：
- **为什么评测不构造 LLM**：检索指标是零成本的，应该每改一处就重跑。
  若评测依赖 LLM 客户端，不仅慢，还会在没配置密钥时无法运行。
- **为什么先跑一次预热查询**：第一次调用要加载 BGE-M3（数秒），
  把它计入延迟会让 p95 毫无意义。预热结果单独丢弃，不写入指标。
- **为什么报告默认名带配置指纹**：同一套代码跑不同开关组合时，
  文件名若固定会互相覆盖。带指纹能并排保存多组实验，便于阶段 3 做对比。
"""

import argparse
import sys
import time
from pathlib import Path

from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.embedding.factory import get_embedder
from shopkeeper_brain.evaluation.dataset import (
    EvalQuestion,
    load_eval_set,
    validate_eval_set,
)
from shopkeeper_brain.evaluation.report import (
    build_report,
    format_console_table,
    write_report,
)
from shopkeeper_brain.evaluation.retrieval_metrics import QueryOutcome
from shopkeeper_brain.knowledge_graph.augmenter import NoopGraphAugmenter
from shopkeeper_brain.pipeline.rag import RAGPipeline
from shopkeeper_brain.retrieval.dense import DenseRetriever
from shopkeeper_brain.storage.factory import get_vector_store
from shopkeeper_brain.utils.logging import configure_logging, get_logger, new_trace_id

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="掌柜智库检索指标评测")
    parser.add_argument(
        "--set",
        dest="eval_set",
        type=Path,
        default=None,
        help="评测集路径，默认取 EVAL_SET_PATH",
    )
    parser.add_argument(
        "--split",
        choices=["all", "dev", "test"],
        default="all",
        help="评测划分。dev 调试用，test 固定配置后只跑一次",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="最多评测多少题，用于冒烟测试",
    )
    parser.add_argument(
        "--ids-file",
        type=Path,
        default=None,
        help="只评测文件中的题号（每行一个），用于跨版本同题集对比",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="召回深度，默认 20（pooling 口径）",
    )
    parser.add_argument(
        "--enable",
        nargs="+",
        default=[],
        metavar="SWITCH",
        help="临时开启消融开关",
    )
    parser.add_argument(
        "--disable",
        nargs="+",
        default=[],
        metavar="SWITCH",
        help="临时关闭消融开关，如 --disable dense",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="报告输出路径。省略时写入 EVAL_REPORT_DIR/retrieval_<split>_<指纹>.json",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="跳过预热查询（首次模型加载会计入延迟）",
    )
    return parser.parse_args(argv)


def build_pipeline(
    *,
    top_k: int,
    enable: tuple[str, ...],
    disable: tuple[str, ...],
) -> RAGPipeline:
    """装配只含检索能力的流水线。"""
    settings = get_settings()
    settings.apply_huggingface_env()
    ablation = settings.to_ablation_config().with_overrides(
        enable=enable,
        disable=disable,
    )
    embedder = get_embedder(settings)
    store = get_vector_store(settings)
    return RAGPipeline(
        retrievers={RecallSource.DENSE: DenseRetriever(embedder, store)},
        ablation=ablation,
        augmenter=NoopGraphAugmenter(),
        top_k_by_source={
            RecallSource.DENSE: max(1, top_k),
            RecallSource.SPARSE: settings.sparse_top_k,
            RecallSource.GRAPH: settings.graph_top_k,
        },
        context_top_k=settings.rerank_top_k,
        tenant_id=settings.default_tenant_id,
    )


def select_questions(
    questions: list[EvalQuestion],
    *,
    split: str,
    limit: int | None,
    ids_file: Path | None = None,
) -> list[EvalQuestion]:
    """按划分、题号白名单与数量筛选题目。"""
    selected = (
        questions
        if split == "all"
        else [question for question in questions if question.split == split]
    )
    if ids_file is not None:
        wanted = {
            line.strip()
            for line in ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        selected = [question for question in selected if question.question_id in wanted]
        missing = wanted - {question.question_id for question in selected}
        if missing:
            raise ValueError(f"题号文件中以下题目不在评测集：{sorted(missing)}")
    if limit is not None:
        selected = selected[:limit]
    return selected


def run_evaluation(
    pipeline: RAGPipeline,
    questions: list[EvalQuestion],
    *,
    top_k: int,
) -> list[QueryOutcome]:
    """逐题检索并记录结果与延迟。

    Args:
        pipeline: 只含检索能力的流水线。
        questions: 待评测题目。
        top_k: 召回深度。

    Returns:
        与题目等长的检索结果。
    """
    outcomes: list[QueryOutcome] = []
    for index, question in enumerate(questions, start=1):
        started = time.perf_counter()
        state = pipeline.retrieve(question.question)
        elapsed_ms = (time.perf_counter() - started) * 1000
        retrieved = state.ranked_chunk_ids[:top_k]
        outcomes.append(
            QueryOutcome(
                question_id=question.question_id,
                dimension=question.dimension,
                retrieved_chunk_ids=tuple(retrieved),
                expected_chunk_ids=question.expected_chunk_ids,
                latency_ms=elapsed_ms,
            )
        )
        logger.info(
            "评测进度",
            index=index,
            total=len(questions),
            question_id=question.question_id,
            dimension=question.dimension,
            gold=len(question.expected_chunk_ids),
            retrieved=len(retrieved),
            latency_ms=round(elapsed_ms, 1),
        )
    return outcomes


def main(argv: list[str] | None = None) -> int:
    """入口。"""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    new_trace_id()
    args = parse_args(argv)

    eval_path = args.eval_set or settings.eval_set_path
    questions = load_eval_set(eval_path)
    selected = select_questions(
        questions,
        split=args.split,
        limit=args.limit,
        ids_file=args.ids_file,
    )
    # 只有完整跑 all 且未截断、未按题号过滤时才要求 PLAN 的 80 题分布；
    # dev 子集、冒烟测试与同题集对比强行要求完整分布只会让评测无法进行。
    validate_eval_set(
        selected,
        require_full_distribution=(
            args.split == "all" and args.limit is None and args.ids_file is None
        ),
    )

    pipeline = build_pipeline(
        top_k=args.top_k,
        enable=tuple(args.enable),
        disable=tuple(args.disable),
    )
    if not args.no_warmup:
        # 预热只承担一次模型加载，不进入任何指标。
        pipeline.retrieve("预热查询")
    outcomes = run_evaluation(pipeline, selected, top_k=args.top_k)

    report = build_report(
        eval_set_path=eval_path,
        split=args.split,
        ablation=pipeline.ablation,
        outcomes=outcomes,
        top_k=args.top_k,
        annotation_gaps=[
            {
                "id": question.question_id,
                "dimension": question.dimension,
                "status": question.annotation_status,
            }
            for question in selected
            if question.answerable and not question.expected_chunk_ids
        ],
        pipeline_config={
            "parser_strategy": settings.parser_strategy,
            "mineru_tier": settings.mineru_tier,
            "image_vision_enabled": settings.image_vision_enabled,
            "chunk_strategy": settings.chunk_strategy,
            "chunk_size": (
                settings.best_practice_chunk_size
                if settings.chunk_strategy == "best_practice"
                else settings.chunk_size
            ),
            "chunk_overlap": (
                settings.best_practice_chunk_overlap
                if settings.chunk_strategy == "best_practice"
                else settings.chunk_overlap
            ),
            "embedding_model": settings.embedding_model,
            "question_ids_file": str(args.ids_file) if args.ids_file else None,
        },
    )
    output = args.output or (
        settings.eval_report_dir
        / f"retrieval_{args.split}_{pipeline.ablation.fingerprint()}.json"
    )
    write_report(output, report)

    print()
    print(format_console_table(report))
    print(f"\n报告已写入：{output}")
    print(f"开关快照：{report['ablation_config']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
