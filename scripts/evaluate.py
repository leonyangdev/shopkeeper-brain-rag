"""RAGAS 生成质量评测入口。

职责：跑完整问答链路收集答案与上下文，再用 RAGAS 四项指标打分，
输出 JSON 明细、Markdown 报告与多轮对比表。

在分层中的位置：脚本入口，同时充当组合根。RAGAS 评分逻辑在能力层
`evaluation/ragas_runner.py`，本脚本只负责装配与落盘。

用法：
    # dev 20 题基线（每次都要花裁判 API 费用，先小样本确认链路）
    uv run python scripts/evaluate.py --split dev --tag round0_baseline
    # 调优后重跑同一批题，并在报告里写明改了什么
    uv run python scripts/evaluate.py --split dev --tag round1_context8 \
        --change "上下文条数 5 → 8，验证 context recall 是否被截断拖低"
    # 最终验收：test 60 题只跑一次，结论以这一轮为准
    uv run python scripts/evaluate.py --split test --tag final_test
    # 只重绘多轮对比表，不重新调用任何模型
    uv run python scripts/evaluate.py --compare round0_baseline round1_context8 \
        --output-dir data/eval/reports/phase7
    # 临时关闭某些开关做对照（与检索评测共用开关语义）
    uv run python scripts/evaluate.py --split dev --disable rerank

设计要点：
- **为什么与 `eval_retrieval.py` 分开**：检索指标零成本、应频繁跑；RAGAS 每题
  要 4~8 次裁判调用，只在关键节点跑。用一个脚本同时做两件事，会让人为了
  看一眼 Recall 而误触发几十次付费调用。
- **为什么调优只在 dev 上做**：test 集反复使用等于数据泄漏，指标会虚高。
  PLAN §6.3 规定 dev 可反复跑、test 固定配置后只跑一次。
- **为什么报告里要写 `change`**：调优对比的价值全在「改了什么 → 指标变化」。
  只留两列数字，半年后没人知道差异来自哪里。
- **为什么评测失败不中断整批**：单题调用失败（模型偶发空响应、裁判超时）
  本身就是结果的一部分。报告里 `errors` 会如实计数，比中断后重跑更诚实。
"""

import argparse
import asyncio
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import ragas

from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.embedding.factory import get_embedder
from shopkeeper_brain.evaluation.dataset import (
    EvalQuestion,
    load_eval_set,
    validate_eval_set,
)
from shopkeeper_brain.evaluation.ragas_runner import (
    METRIC_NAMES,
    BgeRagasEmbedding,
    RagasScorer,
    build_judge,
    collect_samples,
    serialize_results,
    summarize_ragas,
)
from shopkeeper_brain.evaluation.report import (
    build_ragas_report,
    format_ragas_comparison,
    format_ragas_markdown,
    write_report,
)
from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.generation.generator import AnswerGenerator
from shopkeeper_brain.generation.litellm_client import LiteLLMClient
from shopkeeper_brain.generation.prompts import SYSTEM_PROMPT
from shopkeeper_brain.knowledge_graph.augmenter import NoopGraphAugmenter
from shopkeeper_brain.pipeline.rag import RAGPipeline
from shopkeeper_brain.query.factory import (
    build_hypothetical_document_generator,
    build_query_rewriter,
)
from shopkeeper_brain.rerank.factory import get_reranker
from shopkeeper_brain.retrieval.dense import DenseRetriever
from shopkeeper_brain.retrieval.factory import build_graph_retriever
from shopkeeper_brain.retrieval.fusion.factory import build_fusion
from shopkeeper_brain.retrieval.sparse import SparseRetriever
from shopkeeper_brain.storage.factory import get_graph_store, get_vector_store
from shopkeeper_brain.utils.logging import configure_logging, get_logger, new_trace_id

logger = get_logger(__name__)

DEFAULT_OUTPUT_DIR = Path("data/eval/reports/phase7")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="RAGAS 生成质量评测")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tag", default="", help="本次运行的标签，用于报告文件名")
    parser.add_argument(
        "--change",
        default="",
        help="本轮相对上一轮改了什么，写进报告用于调优对比",
    )
    parser.add_argument(
        "--enable", nargs="+", default=[], metavar="SWITCH", help="临时开启开关"
    )
    parser.add_argument(
        "--disable", nargs="+", default=[], metavar="SWITCH", help="临时关闭开关"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="报告目录，默认 data/eval/reports/phase7",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=0,
        help="并发评分的样本数，0 表示用配置里的 RAGAS_CONCURRENCY",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        default=[],
        metavar="TAG",
        help="只对比已有报告，不重新评测",
    )
    parser.add_argument(
        "--compare-output",
        default="comparison.md",
        help="对比表文件名，默认 comparison.md（写入 --output-dir）",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="跳过检索预热（首次模型加载会计入延迟）",
    )
    return parser.parse_args(argv)


def select_questions(
    questions: list[EvalQuestion],
    *,
    split: str,
    limit: int | None,
) -> list[EvalQuestion]:
    """按划分与数量筛选题目。

    这里不校验 80 题完整分布：dev/test 子集本来就不完整，校验会直接报错。
    完整分布由 `--split all` 的调用方保证。
    """
    selected = (
        questions
        if split == "all"
        else [question for question in questions if question.split == split]
    )
    if limit is not None:
        selected = selected[:limit]
    return selected


def build_pipeline(
    settings: Settings, *, enable: tuple[str, ...], disable: tuple[str, ...]
) -> RAGPipeline:
    """装配含生成能力的完整流水线。

    与 `eval_generation.py` 的装配一致：评测看到的答案必须就是线上答案，
    否则 RAGAS 分数无法代表真实系统。
    """
    ablation = settings.to_ablation_config().with_overrides(
        enable=enable,
        disable=disable,
    )
    llm = LiteLLMClient(
        provider=settings.llm_provider,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout_seconds=settings.llm_timeout_seconds,
        enable_thinking=settings.llm_enable_thinking,
    )
    embedder = get_embedder(settings)
    store = get_vector_store(settings)
    # 精排开启时顺序可信，只送 rerank_top_k 条；关闭时按召回顺序，需要更多
    # 上下文才能覆盖黄金 chunk。这条规则与线上链路共用，评测不能另造一套。
    context_top_k = (
        settings.rerank_top_k
        if ablation.enable_rerank
        else settings.generation_context_top_k
    )
    return RAGPipeline(
        retrievers={
            RecallSource.DENSE: DenseRetriever(embedder, store),
            RecallSource.SPARSE: SparseRetriever(embedder, store),
            RecallSource.GRAPH: build_graph_retriever(
                settings, get_graph_store(settings), store
            ),
        },
        ablation=ablation,
        augmenter=NoopGraphAugmenter(),
        generator=AnswerGenerator(
            llm,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        ),
        fusion=build_fusion(settings),
        reranker=get_reranker(settings),
        query_rewriter=build_query_rewriter(settings),
        hypothetical_document_generator=build_hypothetical_document_generator(settings),
        top_k_by_source={
            RecallSource.DENSE: settings.dense_top_k,
            RecallSource.SPARSE: settings.sparse_top_k,
            RecallSource.GRAPH: settings.graph_top_k,
        },
        fusion_top_k=settings.fusion_top_k,
        rerank_candidate_top_k=settings.rerank_candidate_top_k,
        rerank_output_top_k=settings.rerank_output_top_k,
        context_top_k=context_top_k,
        tenant_id=settings.default_tenant_id,
        evidence_budget=settings.evidence_budget,
    )


def build_pipeline_config(
    settings: Settings, *, context_top_k: int
) -> dict[str, object]:
    """生成侧配置快照。

    `config_fingerprint` 只覆盖消融开关和自修正参数，无法区分「上下文从 5 条
    改成 8 条」或「Prompt 改了」。这两类改动恰恰是阶段 7 调优的主要手段，
    因此必须单独记录；Prompt 用哈希表示，避免把整段文本塞进报告。
    """
    return {
        "parser_strategy": settings.parser_strategy,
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
        "reranker_model": settings.reranker_model,
        "dense_top_k": settings.dense_top_k,
        "sparse_top_k": settings.sparse_top_k,
        "fusion_top_k": settings.fusion_top_k,
        "rrf_k": settings.rrf_k,
        "rerank_candidate_top_k": settings.rerank_candidate_top_k,
        "rerank_output_top_k": settings.rerank_output_top_k,
        "context_top_k": context_top_k,
        "generation_context_top_k": settings.generation_context_top_k,
        "llm_model": settings.llm_model,
        "llm_temperature": settings.llm_temperature,
        "llm_max_tokens": settings.llm_max_tokens,
        # Prompt 一改，忠实度可能整体变化；哈希让两轮报告能区分这一点。
        "system_prompt_sha1": hashlib.sha1(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[
            :12
        ],
    }


def build_judge_config(settings: Settings, *, concurrency: int) -> dict[str, object]:
    """裁判快照。换裁判模型或改温度后，两轮分数不可直接比较。"""
    return {
        "model": settings.ragas_judge_model or settings.llm_model,
        "temperature": settings.ragas_judge_temperature,
        "max_tokens": settings.ragas_judge_max_tokens,
        "seed": settings.ragas_seed,
        "concurrency": concurrency,
        "ragas_version": ragas.__version__,
        "metrics": list(METRIC_NAMES),
    }


def default_tag(split: str) -> str:
    """未指定标签时用「划分 + 时间」，避免不同轮次互相覆盖。"""
    return f"{split}_{datetime.now(UTC).strftime('%Y%m%d_%H%M')}"


def compare_reports(output_dir: Path, tags: list[str], output_name: str) -> int:
    """读取已有报告并输出对比表。

    Args:
        output_dir: 报告目录。
        tags: 报告标签列表，按给定顺序作为表格列。
        output_name: 对比表文件名，含扩展名。

    Returns:
        进程退出码。
    """
    reports: list[dict[str, object]] = []
    for tag in tags:
        path = output_dir / f"{tag}.json"
        if not path.is_file():
            print(f"报告不存在：{path}")
            return 1
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    markdown = format_ragas_comparison(reports)
    comparison_path = output_dir / output_name
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"\n对比表：{comparison_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """入口。"""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    new_trace_id()
    args = parse_args(argv)

    output_dir: Path = args.output_dir
    if args.compare:
        return compare_reports(output_dir, list(args.compare), args.compare_output)

    settings.apply_huggingface_env()
    questions = load_eval_set(settings.eval_set_path)
    try:
        validate_eval_set(questions, require_full_distribution=args.split == "all")
    except ShopkeeperBrainError as error:
        print(f"评测集校验失败：{error}")
        return 1
    selected = select_questions(questions, split=args.split, limit=args.limit)
    if not selected:
        print(f"划分 {args.split} 没有题目")
        return 1

    pipeline = build_pipeline(
        settings,
        enable=tuple(args.enable),
        disable=tuple(args.disable),
    )
    if not args.no_warmup:
        # 只预热本地模型（embedding / reranker），不触发 LLM。首次加载几秒，
        # 计入 P95 会让延迟指标失去意义。
        pipeline.retrieve(selected[0].question)

    samples = collect_samples(pipeline, selected)

    concurrency = args.concurrency or settings.ragas_concurrency
    scorer = RagasScorer(
        build_judge(settings),
        BgeRagasEmbedding(get_embedder(settings)),
    )
    results = asyncio.run(scorer.score_all(samples, concurrency=concurrency))
    summary = summarize_ragas(results)

    tag = args.tag or default_tag(args.split)
    context_top_k = (
        settings.rerank_top_k
        if pipeline.ablation.enable_rerank
        else settings.generation_context_top_k
    )
    report = build_ragas_report(
        tag=tag,
        split=args.split,
        eval_set_path=settings.eval_set_path,
        ablation=pipeline.ablation,
        agentic=pipeline.agentic,
        summary=summary,
        samples=serialize_results(results),
        judge=build_judge_config(settings, concurrency=concurrency),
        pipeline_config=build_pipeline_config(settings, context_top_k=context_top_k),
        change=args.change,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{tag}.json"
    markdown_path = output_dir / f"{tag}.md"
    write_report(json_path, report)
    markdown_path.write_text(format_ragas_markdown(report), encoding="utf-8")

    print(format_ragas_markdown(report))
    print(f"报告：{json_path}")
    print(f"明细：{markdown_path}")
    if summary["errors"]:
        # 单题失败已计入报告，不让脚本以非零码退出：CI 会把「模型偶发
        # 空响应」误判成脚本坏了。
        print(f"注意：{summary['errors']} 道题调用失败，已计入报告")
    return 0


if __name__ == "__main__":
    sys.exit(main())
