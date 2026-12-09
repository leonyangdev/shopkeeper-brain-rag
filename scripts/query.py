"""命令行问答入口。

职责：装配检索与生成组件，对单个问题执行完整 RAG 链路并打印答案与引用。

在分层中的位置：脚本入口，同时充当组合根 —— 能力层的具体实现只在这里
被装配成流水线，流水线本身只认抽象。

用法：
    # 基础问答：检索 + 生成，打印答案与引用
    uv run python scripts/query.py "G540 怎么加装内存"
    # 同时打印送进 Prompt 的切片，用于调试检索质量
    uv run python scripts/query.py "G540 怎么加装内存" --show-context
    # 关掉阶段 2 尚未实现的开关，保证开关快照与实际执行一致
    uv run python scripts/query.py "G540 怎么加装内存" --disable rerank sparse fusion query_rewrite
    # 调整召回深度与送进 Prompt 的切片数
    uv run python scripts/query.py "G540 怎么加装内存" --top-k 50 --context-top-k 10
"""

import argparse
import sys
import time

from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.core.ablation import config_fingerprint
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.embedding.factory import get_embedder
from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.generation.generator import AnswerGenerator
from shopkeeper_brain.generation.litellm_client import LiteLLMClient
from shopkeeper_brain.knowledge_graph.augmenter import NoopGraphAugmenter
from shopkeeper_brain.pipeline.rag import RAGPipeline, RAGState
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
    parser = argparse.ArgumentParser(description="掌柜智库命令行问答")
    parser.add_argument("question", nargs="+", help="要提问的问题")
    parser.add_argument(
        "--enable",
        nargs="+",
        default=[],
        metavar="SWITCH",
        help="临时开启消融开关，如 --enable query_rewrite",
    )
    parser.add_argument(
        "--disable",
        nargs="+",
        default=[],
        metavar="SWITCH",
        help="临时关闭消融开关，如 --disable rerank",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="召回深度，默认取 DENSE_TOP_K",
    )
    parser.add_argument(
        "--context-top-k",
        type=int,
        default=None,
        help="送进 Prompt 的切片数，默认取 GENERATION_CONTEXT_TOP_K",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="打印送入 Prompt 的切片，便于调试检索质量",
    )
    return parser.parse_args(argv)


def build_pipeline(
    *,
    top_k: int | None = None,
    context_top_k: int | None = None,
    enable: tuple[str, ...] = (),
    disable: tuple[str, ...] = (),
) -> RAGPipeline:
    """装配问答流水线。

    组合根放在脚本里而不是包内：能力层的具体实现不应被流水线直接 import，
    否则切换模型或存储就要改流水线。这里把「用哪个实现」集中到一处。

    Args:
        top_k: 稠密召回深度。省略时取配置。
        context_top_k: Prompt 上下文条数。省略时取 RERANK_TOP_K。
        enable: 临时开启的开关短名。
        disable: 临时关闭的开关短名。

    Returns:
        装配完成的 RAGPipeline。
    """
    settings = get_settings()
    settings.apply_huggingface_env()
    ablation = settings.to_ablation_config().with_overrides(
        enable=enable,
        disable=disable,
    )

    embedder = get_embedder(settings)
    store = get_vector_store(settings)
    retrievers = {
        RecallSource.DENSE: DenseRetriever(embedder, store),
        RecallSource.SPARSE: SparseRetriever(embedder, store),
        RecallSource.GRAPH: build_graph_retriever(
            settings, get_graph_store(settings), store
        ),
    }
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
    generator = AnswerGenerator(
        llm,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    return RAGPipeline(
        retrievers=retrievers,
        ablation=ablation,
        augmenter=NoopGraphAugmenter(),
        fusion=build_fusion(settings),
        reranker=get_reranker(settings),
        query_rewriter=build_query_rewriter(settings),
        hypothetical_document_generator=build_hypothetical_document_generator(settings),
        generator=generator,
        top_k_by_source={
            RecallSource.DENSE: top_k or settings.dense_top_k,
            RecallSource.SPARSE: settings.sparse_top_k,
            RecallSource.GRAPH: settings.graph_top_k,
        },
        fusion_top_k=settings.fusion_top_k,
        rerank_candidate_top_k=settings.rerank_candidate_top_k,
        rerank_output_top_k=settings.rerank_output_top_k,
        context_top_k=context_top_k
        or (
            settings.rerank_top_k
            if ablation.enable_rerank
            else settings.generation_context_top_k
        ),
        tenant_id=settings.default_tenant_id,
        evidence_budget=settings.evidence_budget,
    )


def _print_contexts(state: RAGState) -> None:
    """打印送入 Prompt 的切片，用于调试检索质量。"""
    print("\n── 送入上下文的切片 ──")
    for index, chunk in enumerate(state.contexts, start=1):
        metadata = chunk.metadata
        print(
            f"[{index}] score={chunk.score:.4f} | {metadata.file_name} "
            f"| 第 {metadata.page_no} 页 | {metadata.chunk_id}"
        )
        if metadata.heading_path:
            print(f"    标题：{metadata.heading_path}")
        print(f"    {chunk.text[:160].replace(chr(10), ' ')}...")


def main(argv: list[str] | None = None) -> int:
    """入口。

    Returns:
        进程退出码。发生异常时返回 1。
    """
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    new_trace_id()
    args = parse_args(argv)
    question = " ".join(args.question)

    pipeline = build_pipeline(
        top_k=args.top_k,
        context_top_k=args.context_top_k,
        enable=tuple(args.enable),
        disable=tuple(args.disable),
    )

    started = time.perf_counter()
    try:
        state = pipeline.ask(question)
    except ShopkeeperBrainError as error:
        logger.error("问答失败", error=str(error))
        print(f"\n问答失败：{error}")
        return 1
    elapsed = time.perf_counter() - started
    answer = state.answer
    assert answer is not None

    print(f"\n问题：{question}")
    print(
        f"trace_id：{state.trace_id} | 配置指纹："
        f"{config_fingerprint(pipeline.ablation, pipeline.agentic)} "
        f"| 耗时：{elapsed:.2f}s"
    )
    print("─" * 60)
    if answer.is_refused:
        print(f"【拒答】{answer.text}")
        print(f"原因：{answer.refused_reason}")
    else:
        print(answer.text)

    if answer.citations:
        print("\n── 引用 ──")
        for citation in answer.citations:
            print(f"{citation.as_label()} {citation.heading_path}".strip())
    else:
        print("\n（无引用）")

    if problems := answer.validate_citations():
        print("\n⚠ 引用校验未通过：")
        for problem in problems:
            print(f"  - {problem}")

    if args.show_context:
        _print_contexts(state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
