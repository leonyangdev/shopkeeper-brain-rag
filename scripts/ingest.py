"""索引入口。

Data Ingestion Pipeline（数据摄取管道）

职责：把语料目录中的 PDF 灌入 Milvus，供后续检索使用。

在分层中的位置：脚本入口，同时充当组合根 —— 能力层的具体实现只在这里
被装配成一条流水线，流水线本身只认抽象。

用法：
    # 索引 data/raw 全量语料，增量写入，不删除已有数据
    uv run python scripts/ingest.py
    # 清库重建：删除并重建 collection 后全量重灌
    uv run python scripts/ingest.py data/raw --recreate
    # 只解析与切片，不加载嵌入模型、不写向量库
    uv run python scripts/ingest.py data/raw --dry-run
    # 跳过扫描件，只重建有文字层的部分（修改切片参数时迭代更快）
    uv run python scripts/ingest.py data/raw --no-ocr
    # 冒烟：按文件名排序只处理前 3 份
    uv run python scripts/ingest.py data/raw --limit 3
    # 导出分组/解析/切片/向量化中间产物，用于排查上游质量问题
    uv run python scripts/ingest.py data/raw --dump-intermediates
    # v2.1：全量使用 MinerU 解析 + 最佳实践切片 + 图片视觉增强
    # 需先安装 mineru、下载本地 Qwen2.5-VL，并启动 MinIO
    # 图片不进向量库，标题/描述/URL 写回 Markdown，随正文切片一起检索与展示
    PARSER_STRATEGY=mineru CHUNK_STRATEGY=best_practice IMAGE_VISION_ENABLED=true \
        uv run python scripts/ingest.py data/raw --recreate
    # v2.1：只切换切片策略，解析仍走原来的文字层自动路由
    CHUNK_STRATEGY=best_practice \
        uv run python scripts/ingest.py data/raw --dry-run --limit 3
"""

import argparse
import sys
from pathlib import Path

from shopkeeper_brain.chunking.factory import build_chunker
from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.embedding.factory import get_embedder
from shopkeeper_brain.image_processing.factory import get_image_describer
from shopkeeper_brain.knowledge_graph.factory import get_entity_extractor
from shopkeeper_brain.knowledge_graph.null_extractor import NullEntityExtractor
from shopkeeper_brain.parsing.factory import build_document_parser
from shopkeeper_brain.pipeline.image_enrichment import ImageEnricher
from shopkeeper_brain.pipeline.indexing import IndexingPipeline, IndexingReport
from shopkeeper_brain.storage.factory import get_object_store, get_vector_store
from shopkeeper_brain.utils.logging import configure_logging, get_logger, new_trace_id

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表，省略时取 `sys.argv[1:]`。

    Returns:
        解析结果。
    """
    parser = argparse.ArgumentParser(description="掌柜智库索引流水线")
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=None,
        help="PDF 文件或目录，默认取设置中的 RAW_DOCS_DIR",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="删除并重建 collection（会清空全部已有向量）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只解析与切片，不加载嵌入模型、不写向量库",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="跳过需要 OCR 的扫描件",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="最多处理多少个文件（按文件名排序），用于冒烟测试",
    )
    parser.add_argument(
        "--dump-intermediates",
        action="store_true",
        help="把分组、解析、元数据、切片、抽取、向量化等中间产物写成 JSON",
    )
    parser.add_argument(
        "--dump-dir",
        type=Path,
        default=None,
        help="中间产物输出目录，指定时自动开启导出（默认 data/intermediates）",
    )
    return parser.parse_args(argv)


def _log_report(report: IndexingReport) -> None:
    """输出索引报告。

    Args:
        report: 索引结果。
    """
    for summary in report.documents:
        logger.info(
            "文档摘要",
            doc_id=summary.doc_id,
            files=list(summary.file_names),
            models=list(summary.product_models),
            method=summary.parse_method,
            status=summary.parse_status,
            pages=summary.page_count,
            chars=summary.char_count,
            chunks=summary.chunk_count,
            merged=summary.merged_files,
        )
    for file_name, reason in report.skipped:
        logger.warning("已跳过", file=file_name, reason=reason)
    for file_name, error in report.failed:
        logger.error("索引失败", file=file_name, error=error)

    logger.info(
        "索引汇总",
        documents=len(report.documents),
        files=report.indexed_files,
        chunks=report.total_chunks,
        skipped=len(report.skipped),
        failed=len(report.failed),
        dry_run=report.dry_run,
        seconds=round(report.duration_seconds, 1),
    )


def _build_image_enricher(
    settings: Settings,
    *,
    dry_run: bool,
) -> ImageEnricher | None:
    """按配置构造图片增强器。

    dry-run 下不构造：图片增强会上传 MinIO，属于外部副作用，
    试运行应当保持只读。
    """
    if dry_run or not settings.image_vision_enabled:
        return None
    describer = get_image_describer(settings)
    if describer is None:
        return None
    return ImageEnricher(
        describer,
        get_object_store(settings),
        min_width=settings.image_min_width,
        min_height=settings.image_min_height,
        max_width=settings.image_max_width,
        jpeg_quality=settings.image_jpeg_quality,
    )


def main(argv: list[str] | None = None) -> int:
    """入口。

    Args:
        argv: 命令行参数。

    Returns:
        进程退出码。有失败文档时返回 1。
    """
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    # 必须在导入模型相关库之前设置离线变量，否则 transformers 会尝试联网。
    settings.apply_huggingface_env()
    new_trace_id()

    args = parse_args(argv)
    target = args.path or settings.raw_docs_dir
    dump_dir = args.dump_dir or (
        settings.intermediate_dump_dir
        if args.dump_intermediates or settings.intermediate_dump_enabled
        else None
    )
    logger.info(
        "开始索引",
        path=str(target),
        recreate=args.recreate,
        dry_run=args.dry_run,
        ocr=not args.no_ocr,
        image_vision=settings.image_vision_enabled,
        intermediate_dump=str(dump_dir) if dump_dir else None,
    )

    pipeline = IndexingPipeline(
        parser=build_document_parser(settings),
        chunker=build_chunker(settings),
        embedder=get_embedder(settings),
        store=get_vector_store(settings),
        # dry-run 要严格只读：真实抽取器会调 LLM 并写 Neo4j，
        # 与「只解析与切片」的语义冲突，也会产生实际费用。
        entity_extractor=(
            NullEntityExtractor() if args.dry_run else get_entity_extractor(settings)
        ),
        tenant_id=settings.default_tenant_id,
        skip_scanned=args.no_ocr,
        dry_run=args.dry_run,
        intermediate_dump_dir=dump_dir,
        image_enricher=_build_image_enricher(settings, dry_run=args.dry_run),
    )
    report = pipeline.index_path(
        target,
        recreate=args.recreate,
        max_files=args.limit,
    )
    _log_report(report)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
