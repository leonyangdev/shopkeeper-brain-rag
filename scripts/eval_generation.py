"""生成质量人工判定辅助入口。

职责：对指定划分的题目跑完整问答链路，把系统回答、引用与参考答案并排
落盘，供人工逐条判定「正确 / 部分正确 / 错误 / 拒答」。

在分层中的位置：脚本入口，同时充当组合根。

用法：
    # 跑 dev 20 题，明细与判定表写到 data/eval/generation/
    uv run python scripts/eval_generation.py --split dev
    # 跑阶段 2 基线：显式关闭阶段 3 的稀疏、融合、精排与查询改写
    uv run python scripts/eval_generation.py --split dev --disable sparse fusion rerank query_rewrite hypothetical_document
    # 冒烟：只跑前 2 题，先确认 LLM 密钥与链路可用再跑全量（每次都花 API 费用）
    uv run python scripts/eval_generation.py --split dev --limit 2

设计要点：
- **为什么生成质量不自动打分**：阶段 2 还没有 RAGAS（阶段 7 才引入）。
  没有参考答案的语义匹配器时，自动关键词比对会把「换个说法的正确答案」
  判错，把「抄了关键词的错误答案」判对。先落盘给人看，比给一个虚假的
  准确率更有价值。
- **为什么与检索评测分开跑**：检索指标零成本、应频繁跑；生成评测要花
  LLM 费用，只在关键节点跑。拆成两个脚本，避免为了看一眼 Recall 就误触发
  20 次 API 调用。
- **为什么保留 `reference_answer` 与引用标签**：人工判定时最需要的三样东西
  就是「标准答案、系统答案、它引用了哪一页」。三者并排，判定一条只需几秒。
"""

import argparse
import json
import sys
import time
from pathlib import Path

from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.embedding.factory import get_embedder
from shopkeeper_brain.evaluation.dataset import load_eval_set
from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.generation.generator import AnswerGenerator
from shopkeeper_brain.generation.litellm_client import LiteLLMClient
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="生成质量人工判定辅助")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--enable", nargs="+", default=[], metavar="SWITCH", help="临时开启开关"
    )
    parser.add_argument(
        "--disable", nargs="+", default=[], metavar="SWITCH", help="临时关闭开关"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/generation/dev_phase2.jsonl"),
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=Path("data/eval/generation/dev_phase2_review.md"),
    )
    return parser.parse_args(argv)


def build_pipeline(
    *,
    enable: tuple[str, ...],
    disable: tuple[str, ...],
) -> RAGPipeline:
    """装配含生成的完整流水线。"""
    settings = get_settings()
    settings.apply_huggingface_env()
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
    # 阶段 2 没有精排，只能靠召回顺序，送 25 条上下文覆盖更多黄金 chunk；
    # 阶段 3 精排后顺序可信，送 5 条即可，避免 Prompt 里塞入低相关切片。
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


def _safe_cell(text: str) -> str:
    """把文本压成单行 Markdown 表格单元格。"""
    return text.replace("\n", " ").replace("|", "\\|").strip()


def write_markdown(path: Path, records: list[dict]) -> None:
    """生成人工判定表。"""
    lines = [
        "# 阶段 2 生成质量人工判定",
        "",
        "判定口径：`正确` / `部分正确` / `错误` / `拒答`。",
        "系统回答与参考答案要点一致记正确；遗漏关键步骤或数值记部分正确；",
        "与资料冲突记错误；应作答却拒答记错误，应拒答而作答也记错误。",
        "",
        "| 题号 | 维度 | 问题 | 参考答案要点 | 系统回答 | 引用 | 判定 |",
        "|---|---|---|---|---|---|---|",
    ]
    for record in records:
        citations = "、".join(
            f"[{item['index']}] {item['file_name']} p{item['page_no']}"
            for item in record.get("citations", [])
        )
        lines.append(
            "| {id} | {dimension} | {question} | {reference} | {answer} | "
            "{citations} | {judgement} |".format(
                id=record["id"],
                dimension=record["dimension"],
                question=_safe_cell(record["question"]),
                reference=_safe_cell(record.get("reference_answer", "")),
                answer=_safe_cell(record.get("answer", "")),
                citations=_safe_cell(citations) or "—",
                judgement=record.get("judgement", "待复核"),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """入口。"""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    new_trace_id()
    args = parse_args(argv)

    questions = load_eval_set(settings.eval_set_path)
    selected = [
        question
        for question in questions
        if args.split == "all" or question.split == args.split
    ]
    if args.limit is not None:
        selected = selected[: args.limit]
    pipeline = build_pipeline(
        enable=tuple(args.enable),
        disable=tuple(args.disable),
    )

    records: list[dict] = []
    for index, question in enumerate(selected, start=1):
        started = time.perf_counter()
        try:
            state = pipeline.ask(question.question)
            answer = state.answer
            assert answer is not None
            record = {
                "id": question.question_id,
                "dimension": question.dimension,
                "question": question.question,
                "reference_answer": question.reference_answer,
                "answerable": question.answerable,
                "status": str(answer.status),
                "refused_reason": answer.refused_reason,
                "answer": answer.text,
                "citations": [
                    {
                        "index": citation.index,
                        "chunk_id": citation.chunk_id,
                        "file_name": citation.file_name,
                        "page_no": citation.page_no,
                        "heading_path": citation.heading_path,
                    }
                    for citation in answer.citations
                ],
                "expected_chunk_ids": list(question.expected_chunk_ids),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                "judgement": "待复核",
            }
        except ShopkeeperBrainError as error:
            logger.error(
                "生成失败",
                question_id=question.question_id,
                error=str(error),
            )
            record = {
                "id": question.question_id,
                "dimension": question.dimension,
                "question": question.question,
                "reference_answer": question.reference_answer,
                "answerable": question.answerable,
                "status": "error",
                "answer": f"调用失败：{error}",
                "citations": [],
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                "judgement": "待复核",
            }
        records.append(record)
        logger.info(
            "生成评测进度",
            index=index,
            total=len(selected),
            question_id=question.question_id,
            status=record["status"],
            citations=len(record["citations"]),
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as sink:
        for record in records:
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_markdown(args.markdown, records)

    answered = sum(1 for record in records if record["status"] == "answered")
    refused = sum(1 for record in records if record["status"] == "refused")
    errors = sum(1 for record in records if record["status"] == "error")
    print(
        f"\n生成评测完成：{len(records)} 题，作答 {answered}，拒答 {refused}，"
        f"失败 {errors}"
    )
    print(f"明细：{args.output}")
    print(f"判定表：{args.markdown}")
    if errors:
        # 单题调用失败是评测结果的一部分（记入判定表），不应让整个脚本
        # 以非零码退出 —— 否则 CI 会把「模型偶发空响应」误判成脚本坏了。
        print(f"注意：{errors} 条 LLM 调用失败，已按错误计入判定表")
    return 0


if __name__ == "__main__":
    sys.exit(main())
