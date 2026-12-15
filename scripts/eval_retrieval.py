"""检索指标评测入口。

职责：对评测集逐题检索，计算 Recall@{1,3,5}、MRR@10、HitRate@5，
按维度拆解输出控制台表格并写入 JSON 报告。

在分层中的位置：脚本入口，同时充当组合根。

用法：
    # 只跑 dev 20 题：调试用，可反复跑，不要求 80 题完整分布
    uv run python scripts/eval_retrieval.py --split dev
    # 配置冻结后一次检索，按 all、dev、test 三种口径汇总同一批结果
    uv run python scripts/eval_retrieval.py --split all --report-splits
    # 冒烟：只跑前 5 题，先确认检索链路能跑通
    uv run python scripts/eval_retrieval.py --split dev --limit 5
    # 只关闭精排开关，在相同召回深度下观察原始顺序
    uv run python scripts/eval_retrieval.py --split dev --disable rerank
    # 指定报告路径，便于阶段对比时并排保存两份结果
    uv run python scripts/eval_retrieval.py --split dev --output /tmp/retrieval-dev.json
    # 只评测指定题号（用于跨版本同题集对比）；每行一个题号，# 开头为注释
    uv run python scripts/eval_retrieval.py --ids-file data/eval/annotation/v2_scored_ids.txt
    # 跳过预热：首次模型加载会计入延迟，只有在乎冷启动耗时时才这样用
    uv run python scripts/eval_retrieval.py --no-warmup
    # 阶段 3：一次跑完 A~F 消融矩阵，报告与汇总表写到 phase3 目录
    uv run python scripts/eval_retrieval.py --matrix \
        --ids-file data/eval/annotation/v2_scored_ids.txt
    # 阶段 5：矩阵包含 G（D + 图谱召回），需先完成图谱抽取与索引
    uv run python scripts/eval_retrieval.py --matrix
    # 调自修正参数做消融：只覆盖当前实验需要的值，其余沿用服务端配置
    uv run python scripts/eval_retrieval.py \
        --enable self_correction --agentic max_retry=1 context_quality_threshold=0.5

设计要点：
- **检索指标本身不需要裁判模型**。开启改写、HyDE 或自修正仍可能在
  检索过程中调用 LLM。调试本地组合时应显式关闭这三项。
- **为什么先跑一次预热查询**：第一次调用要加载 BGE-M3（数秒），
  把它计入延迟会让 p95 毫无意义。预热结果单独丢弃，不写入指标。
- **为什么报告默认名带配置指纹**：同一套代码跑不同开关组合时，
  文件名若固定会互相覆盖。带指纹能并排保存多组实验，便于阶段 3 做对比。
"""

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.core.ablation import config_fingerprint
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
from shopkeeper_brain.pipeline.budget import RetrievalBudget
from shopkeeper_brain.pipeline.factory import build_rag_pipeline
from shopkeeper_brain.pipeline.rag import RAGPipeline
from shopkeeper_brain.query.factory import (
    build_hypothetical_document_generator,
    build_query_rewriter,
)
from shopkeeper_brain.rerank.factory import get_reranker
from shopkeeper_brain.retrieval.fusion.factory import build_fusion
from shopkeeper_brain.storage.factory import get_graph_store, get_vector_store
from shopkeeper_brain.utils.logging import configure_logging, get_logger, new_trace_id

logger = get_logger(__name__)

# PLAN §5.5 的单一变量矩阵。各组显式覆盖初始开关，新增技术在 run_matrix 中关掉，
# 因此不受 `.env` 当前取值影响 —— 否则某个开关在 `.env` 里被打开，
# 矩阵的「只比上一组多一项」就不成立了。
MATRIX_GROUPS: tuple[dict[str, object], ...] = (
    {
        "key": "A_dense_baseline",
        "label": "A = 稠密基线",
        "baseline": None,
        "enable": ("dense",),
        "disable": (
            "sparse",
            "fusion",
            "rerank",
            "query_rewrite",
            "hypothetical_document",
            "graph",
            "self_correction",
        ),
    },
    {
        "key": "B_sparse",
        "label": "B = A + 稀疏召回",
        "baseline": "A_dense_baseline",
        "enable": ("dense", "sparse"),
        "disable": (
            "fusion",
            "rerank",
            "query_rewrite",
            "hypothetical_document",
            "graph",
            "self_correction",
        ),
    },
    {
        "key": "C_rrf",
        "label": "C = B + RRF 融合",
        "baseline": "B_sparse",
        "enable": ("dense", "sparse", "fusion"),
        "disable": (
            "rerank",
            "query_rewrite",
            "hypothetical_document",
            "graph",
            "self_correction",
        ),
    },
    {
        "key": "D_rerank",
        "label": "D = C + 精排",
        "baseline": "C_rrf",
        "enable": ("dense", "sparse", "fusion", "rerank"),
        "disable": (
            "query_rewrite",
            "hypothetical_document",
            "graph",
            "self_correction",
        ),
    },
    {
        "key": "E_query_rewrite",
        "label": "E = D + 查询改写",
        "baseline": "D_rerank",
        "enable": ("dense", "sparse", "fusion", "rerank", "query_rewrite"),
        "disable": ("hypothetical_document", "graph", "self_correction"),
    },
    {
        "key": "F_hyde",
        "label": "F = D + HyDE",
        "baseline": "D_rerank",
        "enable": ("dense", "sparse", "fusion", "rerank", "hypothetical_document"),
        "disable": ("query_rewrite", "graph", "self_correction"),
    },
    {
        "key": "G_graph",
        "label": "G = D + 图谱召回",
        "baseline": "D_rerank",
        "enable": ("dense", "sparse", "fusion", "rerank", "graph"),
        "disable": ("query_rewrite", "hypothetical_document", "self_correction"),
    },
    {
        # 阶段 6：单一变量原则下只比 G 多开自修正。查询改写保持关闭 ——
        # 环里的「重试改写」不受该开关约束（见 RAGPipeline.rewrite 的说明），
        # 所以这里关掉它不会让自修正失效，反而能避免把 E 组的无条件改写成
        # 混进 H 的增益里。
        "key": "H_self_correction",
        "label": "H = G + 自修正回环",
        "baseline": "G_graph",
        "enable": ("dense", "sparse", "fusion", "rerank", "graph", "self_correction"),
        "disable": ("query_rewrite", "hypothetical_document"),
    },
)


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
        "--report-splits",
        action="store_true",
        help="仅适用于单组全量验收。用相同结果额外写出 .dev.json 和 .test.json",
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
        help="稠密召回和报告榜单深度，默认 20。稀疏与图谱使用各自配置",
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
        "--agentic",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "临时覆盖 Agentic 参数（重试次数、质量阈值等），如 "
            "--agentic max_retry=1 context_quality_threshold=0.5。"
            "可用参数见 core/agentic.py"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="报告输出路径。省略时写入 EVAL_REPORT_DIR/retrieval_<split>_<指纹>.json",
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="按 PLAN §5.5 自动跑 A~H 消融实验，输出每组报告与汇总表",
    )
    parser.add_argument(
        "--groups",
        default=None,
        metavar="KEYS",
        help=(
            "只跑矩阵中的指定组，逗号分隔，如 `H_self_correction`。"
            "用于在已有 A~G 报告的基础上单独补测新组，不必重跑全部基线"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="--matrix 的报告目录，默认 EVAL_REPORT_DIR/phase3",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="跳过预热查询（首次模型加载会计入延迟）",
    )
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k 必须为正整数")
    if args.report_splits and (
        args.split != "all" or args.matrix or args.limit is not None or args.ids_file
    ):
        parser.error("--report-splits 仅适用于未筛选的单组 --split all 评测")
    return args


def parse_agentic_overrides(pairs: list[str]) -> dict[str, str]:
    """把 `KEY=VALUE` 形式的命令行参数解析成覆盖字典。

    非法字段名与非数值由 `AgenticConfig.with_overrides` 统一校验，
    这里只负责拆分 —— 校验规则只有一处，脚本与 API 不会各写一套。
    """
    overrides: dict[str, str] = {}
    for item in pairs:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise SystemExit(f"--agentic 需要 KEY=VALUE 形式，收到 {item!r}")
        overrides[key.strip()] = value.strip()
    return overrides


def build_pipeline(
    *,
    top_k: int,
    enable: tuple[str, ...],
    disable: tuple[str, ...],
    agentic_overrides: dict[str, str] | None = None,
) -> RAGPipeline:
    """装配只含检索能力的流水线。"""
    settings = get_settings()
    settings.apply_huggingface_env()
    ablation = settings.to_ablation_config().with_overrides(
        enable=enable,
        disable=disable,
    )
    agentic = settings.to_agentic_config().with_overrides(agentic_overrides or {})
    embedder = get_embedder(settings)
    store = get_vector_store(settings)
    graph_store = get_graph_store(settings)
    return build_rag_pipeline(
        settings,
        embedder=embedder,
        vector_store=store,
        graph_store=graph_store,
        ablation=ablation,
        # 检索指标只关心排序与关系链是否带回；增强步骤在生成阶段才生效，
        # 这里用空实现避免评测时重复查一遍图。
        augmenter=NoopGraphAugmenter(),
        fusion=build_fusion(settings),
        reranker=get_reranker(settings),
        query_rewriter=build_query_rewriter(settings),
        hypothetical_document_generator=build_hypothetical_document_generator(settings),
        budget=RetrievalBudget.for_evaluation(settings, top_k),
        agentic=agentic,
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
        graph_chunks = state.recall_results.get(RecallSource.GRAPH, ())
        vector_ids = dict.fromkeys(
            chunk.chunk_id
            for source in (RecallSource.DENSE, RecallSource.SPARSE)
            for chunk in state.recall_results.get(source, ())
        )
        outcomes.append(
            QueryOutcome(
                question_id=question.question_id,
                dimension=question.dimension,
                retrieved_chunk_ids=tuple(retrieved),
                expected_chunk_ids=question.expected_chunk_ids,
                latency_ms=elapsed_ms,
                graph_candidates=len(graph_chunks),
                graph_paths=sum(len(chunk.graph_paths or ()) for chunk in graph_chunks),
                graph_chunk_ids=tuple(chunk.chunk_id for chunk in graph_chunks),
                vector_chunk_ids=tuple(vector_ids),
                fused_chunk_ids=state.fused_chunk_ids,
                rerank_input_chunk_ids=state.rerank_input_chunk_ids,
                semantic_chunk_ids=state.semantic_chunk_ids,
                scoped_doc_ids=state.scoped_doc_ids,
                expected_doc_ids=question.expected_doc_ids,
                context_ids=tuple(chunk.chunk_id for chunk in state.contexts),
                evidence_iteration_queries=state.evidence_iteration_queries,
                evidence_completed_chunks=state.evidence_completed_chunks,
                evidence_required_hops=state.evidence_required_hops,
                evidence_covered_hops=state.evidence_covered_hops,
                # 自修正的代价与收益必须一起记录：H 组的指标若不配这三个数字，
                # 就无法判断提升是否值得。
                llm_calls=state.llm_calls,
                attempts=state.attempts,
                refused=state.refused,
                context_quality=state.quality_score,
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


def build_pipeline_config(
    settings: Settings,
    *,
    top_k: int,
    ids_file: Path | None,
) -> dict[str, object]:
    """构造报告里的非消融配置快照。

    为什么要把解析/切片/检索参数一起写进报告：`config_fingerprint` 只覆盖
    消融开关与自修正参数，无法区分「换了切分策略」或「改了召回深度」。没有这些
    字段，两次报告的差异就无法解释。
    """
    return {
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
        "embedding_device": settings.embedding_device,
        "reranker_model": settings.reranker_model,
        "rerank_device": settings.rerank_device,
        **asdict(RetrievalBudget.for_evaluation(settings, top_k)),
        "dense_search_ef": settings.dense_search_ef,
        "rrf_k": settings.rrf_k,
        "rrf_weight_dense": settings.rrf_weight_dense,
        "rrf_weight_sparse": settings.rrf_weight_sparse,
        "question_ids_file": str(ids_file) if ids_file else None,
        # 图谱配置进报告：G 组与 D 组的差异必须能区分「图谱本身」与
        # 「跳数/召回深度变了」。抽取模型也记录，方便判断图谱质量来源。
        "neo4j_enabled": settings.neo4j_enabled,
        "graph_entity_types": settings.graph_entity_type_list,
        "graph_max_hops": settings.graph_max_hops,
        "graph_retrieval_strategy": settings.graph_retrieval_strategy,
        "milvus_collection": settings.milvus_collection,
        "neo4j_database": settings.neo4j_database,
        "graph_source_chunk_limit": settings.graph_source_chunk_limit,
        "graph_min_evidence_chars": settings.graph_min_evidence_chars,
        "rrf_weight_graph": settings.rrf_weight_graph,
        "evidence_budget": asdict(settings.evidence_budget),
        "graph_extract_strategy_setting": settings.graph_extract_strategy,
        "graph_extract_model": (settings.graph_extract_model or settings.llm_model)
        if settings.graph_extract_strategy == "llm"
        else None,
        "graph_extract_window_chars": settings.graph_extract_window_chars,
    }


def build_annotation_gaps(selected: list[EvalQuestion]) -> list[dict[str, str]]:
    """列出「有证据但当前索引未覆盖、因此未计分」的题目。"""
    return [
        {
            "id": question.question_id,
            "dimension": question.dimension,
            "status": question.annotation_status,
        }
        for question in selected
        if question.answerable and not question.expected_chunk_ids
    ]


def _selected_groups(args: argparse.Namespace) -> tuple[dict[str, object], ...]:
    """按 `--groups` 筛选要跑的矩阵组。

    Args:
        args: 命令行参数。

    Returns:
        选中的组定义，顺序与 `MATRIX_GROUPS` 一致（保证汇总表顺序稳定）。

    Raises:
        ValueError: 出现未知组名。
    """
    if not args.groups:
        return MATRIX_GROUPS
    wanted = {item.strip() for item in str(args.groups).split(",") if item.strip()}
    known = {str(group["key"]) for group in MATRIX_GROUPS}
    unknown = wanted - known
    if unknown:
        raise ValueError(f"未知的矩阵组: {sorted(unknown)}；可用组: {sorted(known)}")
    return tuple(group for group in MATRIX_GROUPS if str(group["key"]) in wanted)


def run_matrix(
    args: argparse.Namespace,
    settings: Settings,
    *,
    eval_path: Path,
    selected: list[EvalQuestion],
) -> int:
    """按消融矩阵跑完 A~G 并输出汇总。

    Args:
        args: 命令行参数。
        settings: 全局配置。
        eval_path: 评测集路径。
        selected: 已筛选的题目。

    Returns:
        进程退出码。
    """
    # 组筛选：默认跑完整矩阵（现在到 H）。补测单个新组时用 --groups，
    # 避免为了一个变量重跑前面所有基线（那是几分钟到十几分钟的模型延迟）。
    groups = _selected_groups(args)
    # 目录按「最新阶段」命名：包含自修正的矩阵写进 phase6，
    # 这样看板取新组时不会和历史报告混在同一层目录里。
    if any("self_correction" in tuple(group["enable"]) for group in groups):  # type: ignore[arg-type]
        report_set = "phase6"
    else:
        report_set = "phase5" if settings.neo4j_enabled else "phase3"
    output_dir = args.output_dir or (settings.eval_report_dir / report_set)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not settings.neo4j_enabled:
        print(
            "警告：NEO4J_ENABLED=false，G 组图谱召回会始终为空，"
            "结果将与 D 组相同。请先启用 Neo4j 并完成图谱索引。"
        )
    pipeline_config = build_pipeline_config(
        settings,
        top_k=args.top_k,
        ids_file=args.ids_file,
    )
    annotation_gaps = build_annotation_gaps(selected)
    agentic_overrides = parse_agentic_overrides(args.agentic)

    if not args.no_warmup:
        # 只预热模型加载，不跑 LLM。若用 E/F 组预热，会额外消耗一次改写调用，
        # 而且预热结果不写入指标，纯属浪费。
        warmup = build_pipeline(
            top_k=args.top_k,
            enable=("dense",),
            disable=(
                "sparse",
                "fusion",
                "rerank",
                "query_rewrite",
                "hypothetical_document",
                "graph",
                "self_correction",
            ),
            agentic_overrides=agentic_overrides,
        )
        warmup.retrieve("预热查询")

    records: list[dict[str, object]] = []
    # A~G 只度量原矩阵里的变量。多跳组合用单次评测单独启用。
    evidence_switches = (
        "hop_aware_reranking",
        "graph_score_fusion",
        "dynamic_top_k",
        "iterative_retrieval",
        "evidence_completion",
        "product_scope",
        "contextual_reranking",
        "graph_coverage",
    )
    for group in groups:
        key = str(group["key"])
        label = str(group["label"])
        pipeline = build_pipeline(
            top_k=args.top_k,
            enable=tuple(group["enable"]),  # type: ignore[arg-type]
            disable=tuple(group["disable"]) + evidence_switches,  # type: ignore[arg-type]
            agentic_overrides=agentic_overrides,
        )
        outcomes = run_evaluation(pipeline, selected, top_k=args.top_k)
        report = build_report(
            eval_set_path=eval_path,
            split=args.split,
            ablation=pipeline.ablation,
            agentic=pipeline.agentic,
            outcomes=outcomes,
            top_k=args.top_k,
            annotation_gaps=annotation_gaps,
            pipeline_config=pipeline_config,
        )
        report_path = output_dir / f"{key}.json"
        write_report(report_path, report)
        records.append(
            {
                "key": key,
                "label": label,
                "baseline": group.get("baseline"),
                "path": report_path,
                "report": report,
            }
        )
        print()
        print(f"[{key}] {label}")
        print(format_console_table(report))

    summary_json, summary_markdown = write_matrix_summary(
        output_dir,
        eval_path=eval_path,
        split=args.split,
        top_k=args.top_k,
        selected=selected,
        records=records,
    )
    print(f"\n矩阵汇总 JSON：{summary_json}")
    print(f"矩阵汇总 Markdown：{summary_markdown}")
    return 0


def write_matrix_summary(
    output_dir: Path,
    *,
    eval_path: Path,
    split: str,
    top_k: int,
    selected: list[EvalQuestion],
    records: list[dict[str, object]],
) -> tuple[Path, Path]:
    """把矩阵结果写成 JSON 与 Markdown。

    Returns:
        `(json_path, markdown_path)`。
    """
    generated_at = datetime.now(UTC).isoformat()
    groups: list[dict[str, object]] = []
    for record in records:
        report = record["report"]
        assert isinstance(report, dict)
        metrics = report["metrics"]
        assert isinstance(metrics, dict)
        overall = metrics["overall"]
        assert isinstance(overall, dict)
        groups.append(
            {
                "key": record["key"],
                "label": record["label"],
                "baseline": record.get("baseline"),
                "report_path": str(record["path"]),
                "ablation_config": report["ablation_config"],
                # 参数快照必须和开关一起留在汇总里：只看开关无法判断
                # 两组 H 的自修正强度是否相同。
                "agentic_config": report.get("agentic_config", {}),
                "config_fingerprint": report["config_fingerprint"],
                "metrics": overall,
                "by_dimension": metrics["by_dimension"],
                "latency_ms": report["latency_ms"],
                "graph": report.get("graph", {}),
                "self_correction": report.get("self_correction", {}),
            }
        )

    summary = {
        "generated_at": generated_at,
        "eval_set": str(eval_path),
        "split": split,
        "top_k": top_k,
        "questions_total": len(selected),
        "questions_scored": (
            groups[0]["metrics"]["evaluated"] if groups else 0  # type: ignore[index]
        ),
        "groups": groups,
    }
    json_path = output_dir / "matrix_summary.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    markdown_path = output_dir / "matrix_summary.md"
    markdown_path.write_text(
        _render_matrix_markdown(summary),
        encoding="utf-8",
    )
    return json_path, markdown_path


def _render_matrix_markdown(summary: dict[str, object]) -> str:
    """把矩阵汇总渲染成 Markdown 报告。"""
    groups = summary["groups"]
    assert isinstance(groups, list)
    lines: list[str] = [
        "# 消融矩阵（A~H）",
        "",
        "- **评测集**：`" + str(summary["eval_set"]) + "`",
        "- **划分**：`" + str(summary["split"]) + "`",
        "- **题数**："
        + str(summary["questions_total"])
        + "，计分 "
        + str(summary["questions_scored"])
        + "（`out_of_scope` 无黄金 chunk，不参与检索指标）",
        "- **稠密召回与报告深度**：top-" + str(summary["top_k"]),
        "- **生成时间**：" + str(summary["generated_at"]),
        "",
        "## 整体指标",
        "",
        "> Δ 的对照关系：B vs A、C vs B、D vs C、E vs D、F vs D。"
        "E 与 F 是平行对照，F 不与 E 比较。",
        "",
        "| 组 | Recall@1 | Recall@3 | Recall@5 | ΔR@5 | MRR@10 | ΔMRR | HitRate@5 | 平均LLM | mean ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_key = {
        str(group["key"]): group
        for group in groups
        if isinstance(group, dict) and "key" in group
    }
    for group in groups:
        assert isinstance(group, dict)
        metrics = group["metrics"]
        assert isinstance(metrics, dict)
        recall = metrics["recall"]
        hit = metrics["hit_rate"]
        latency = group["latency_ms"]
        assert isinstance(recall, dict) and isinstance(hit, dict)
        assert isinstance(latency, dict)
        r5 = float(recall["5"])
        mrr = float(metrics["mrr_at_k"])
        baseline_key = group.get("baseline")
        baseline_group = by_key.get(str(baseline_key)) if baseline_key else None
        if not isinstance(baseline_group, dict):
            # 只补测部分组时基线不在本次结果里（例如只跑 H，G 来自上一轮）。
            # 缺基线就留空，而不是拿别的组冒充 —— 错误的对照比没有对照更糟。
            delta_r5 = "—"
            delta_mrr = "—"
        else:
            baseline_metrics = baseline_group["metrics"]
            assert isinstance(baseline_metrics, dict)
            baseline_recall = baseline_metrics["recall"]
            assert isinstance(baseline_recall, dict)
            delta_r5 = f"{(r5 - float(baseline_recall['5'])) * 100:+.2f} pp"
            delta_mrr = f"{mrr - float(baseline_metrics['mrr_at_k']):+.4f}"
        self_correction = group.get("self_correction") or {}
        assert isinstance(self_correction, dict)
        mean_llm = float(self_correction.get("mean_llm_calls", 0.0))
        lines.append(
            "| "
            + f"{group['label']} "
            + f"| {float(recall['1']):.4f} "
            + f"| {float(recall['3']):.4f} "
            + f"| {r5:.4f} "
            + f"| {delta_r5} "
            + f"| {mrr:.4f} "
            + f"| {delta_mrr} "
            + f"| {float(hit['5']):.4f} "
            + f"| {mean_llm:.2f} "
            + f"| {float(latency['mean']):.0f} "
            + f"| {float(latency['p95']):.0f} |"
        )

    dimensions = ["single_hop", "multi_hop", "exact_code", "table_figure"]
    for metric_name, metric_key in (("Recall@5", "5"), ("MRR@10", "mrr_at_k")):
        lines.extend(
            [
                "",
                f"## 分维度 {metric_name}",
                "",
                "| 维度 | " + " | ".join(str(g["label"]) for g in groups) + " |",
                "|---|" + "---:|" * len(groups),
            ]
        )
        for dimension in dimensions:
            cells: list[str] = []
            for group in groups:
                by_dimension = group["by_dimension"]
                assert isinstance(by_dimension, dict)
                bundle = by_dimension.get(dimension)
                if not isinstance(bundle, dict) or not bundle.get("evaluated"):
                    cells.append("—")
                    continue
                if metric_key == "mrr_at_k":
                    cells.append(f"{float(bundle['mrr_at_k']):.4f}")
                else:
                    recall = bundle["recall"]
                    assert isinstance(recall, dict)
                    cells.append(f"{float(recall[metric_key]):.4f}")
            lines.append(f"| {dimension} | " + " | ".join(cells) + " |")

    # 图谱路统计单独成表：整体 Recall 看不出图谱是真贡献还是重复召回，
    # 这里展示「多少题图谱路有结果、平均带回多少条关系链」。
    graph_rows = [
        group
        for group in groups
        if isinstance(group.get("graph"), dict)
        and int(group["graph"].get("questions_with_recall", 0)) > 0
    ]
    if graph_rows:
        lines.extend(
            [
                "",
                "## 图谱路统计",
                "",
                "| 组 | 图谱有结果的题数 | 命中率 | 平均候选数 | 关系链总数 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for group in graph_rows:
            graph = group["graph"]
            assert isinstance(graph, dict)
            lines.append(
                f"| {group['label']} | {graph['questions_with_recall']} "
                f"| {float(graph['recall_rate']):.4f} "
                f"| {float(graph['mean_candidates']):.2f} "
                f"| {graph['paths_total']} |"
            )

    lines.extend(
        [
            "",
            "## 读表说明",
            "",
            "- **ΔR@5 / ΔMRR 相对上一组**，不是相对 A。单一变量原则下，"
            "这一步的差值才能归因到新加入的那项技术。",
            "- **延迟包含该组启用的全部步骤**：E/F 含 LLM 调用，D 含 cross-encoder "
            "逐对打分，因此延迟差异是真实代价，不应只看指标。",
            "- **`out_of_scope` 不参与检索指标**：12 道题没有黄金 chunk，"
            "强行计入会把分母撑大或除零。",
            "- **「平均LLM」是每题的平均 LLM 调用次数**：H 组每多一轮重试就多一次"
            "改写调用，这个数字和 p95 延迟一起构成自修正的代价。"
            "A~G 组没有自修正，该列恒为 0。",
        ]
    )
    return "\n".join(lines) + "\n"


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
    # 如果有题被漏分组，分组报告加起来会与全量结果对不上。先校验再调用
    # 检索器，避免评完测试集才发现需要返工。
    if args.report_splits and {question.split for question in selected} != {
        "dev",
        "test",
    }:
        raise SystemExit("--report-splits 要求完整的 dev 与 test 划分")

    if args.matrix:
        if args.output is not None:
            raise SystemExit("--matrix 与 --output 不能同时使用，请用 --output-dir")
        return run_matrix(
            args,
            settings,
            eval_path=eval_path,
            selected=selected,
        )

    pipeline = build_pipeline(
        top_k=args.top_k,
        enable=tuple(args.enable),
        disable=tuple(args.disable),
        agentic_overrides=parse_agentic_overrides(args.agentic),
    )
    if not args.no_warmup:
        # 预热只承担一次模型加载，不进入任何指标。
        pipeline.retrieve("预热查询")
    outcomes = run_evaluation(pipeline, selected, top_k=args.top_k)

    output = args.output or (
        settings.eval_report_dir / f"retrieval_{args.split}_"
        f"{config_fingerprint(pipeline.ablation, pipeline.agentic)}.json"
    )
    pipeline_config = build_pipeline_config(
        settings, top_k=args.top_k, ids_file=args.ids_file
    )
    pipeline_config["eval_set_sha256"] = hashlib.sha256(
        eval_path.read_bytes()
    ).hexdigest()

    def summarize(split: str, path: Path) -> dict[str, object]:
        """按题号从同一轮结果汇总，避免为拿分组指标再次访问测试集。"""
        subset = [q for q in selected if split == "all" or q.split == split]
        ids = {q.question_id for q in subset}
        report = build_report(
            eval_set_path=eval_path,
            split=split,
            ablation=pipeline.ablation,
            agentic=pipeline.agentic,
            outcomes=[item for item in outcomes if item.question_id in ids],
            top_k=args.top_k,
            annotation_gaps=build_annotation_gaps(subset),
            pipeline_config=pipeline_config,
        )
        write_report(path, report)
        return report

    report = summarize(args.split, output)
    if args.report_splits:
        for split in ("dev", "test"):
            path = output.with_suffix(f".{split}.json")
            summarize(split, path)
            print(f"{split} 分组报告已写入：{path}")

    print()
    print(format_console_table(report))
    print(f"\n报告已写入：{output}")
    print(f"开关快照：{report['ablation_config']}")
    print(f"Agentic 参数：{report['agentic_config']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
