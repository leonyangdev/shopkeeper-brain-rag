"""为已有索引回填稀疏向量。

职责：读取 Milvus 中已有切片，用本地 BGE-M3 重新计算稀疏向量并写回，
不重新解析 PDF、不重新切片，因此 chunk_id 与评测集黄金标注保持稳定。

在分层中的位置：维护脚本入口。它直接使用具体的 Milvus 存储实现，
因为「回填原始行」是存储维护操作，不属于业务能力层的抽象契约。

用法：
    # 全量回填（首次运行阶段 3 时使用）
    uv run python scripts/backfill_sparse_vectors.py
    # 只回填某一份文档，便于先在小范围内验证
    uv run python scripts/backfill_sparse_vectors.py --doc-id 0e558b28-796d-5940-9034-757ed5524046
    # 试运行：只统计将写入多少条、稀疏词项多少，不写 Milvus
    uv run python scripts/backfill_sparse_vectors.py --dry-run
    # 只处理前 20 条，用于冒烟
    uv run python scripts/backfill_sparse_vectors.py --limit 20

为什么需要回填而不是直接重建：
阶段 1~2 的索引只写了稠密向量，`sparse_vector` 字段是空字典。完整重建会
重新解析 38 份 PDF（MinerU 全量耗时很长），而且一旦解析器有细微变化，
chunk 边界与黄金标注就可能漂移。回填只重算向量，不碰文本与主键，是
「换向量化能力但不换索引内容」的最小变更。
"""

import argparse
import sys

from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.embedding.factory import get_embedder
from shopkeeper_brain.storage.milvus_store import MilvusVectorStore
from shopkeeper_brain.utils.logging import configure_logging, get_logger, new_trace_id

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="为已有索引回填稀疏向量")
    parser.add_argument(
        "--doc-id",
        default=None,
        help="只回填指定文档 ID；省略时回填全部切片",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10000,
        help="最多读取多少条切片。Milvus 单次 query 上限为 16384",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="向量化批大小。越大越快，但显存/内存占用越高",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只计算并打印统计，不写回 Milvus",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """入口。"""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    # 必须在加载模型前设置离线变量。
    settings.apply_huggingface_env()
    new_trace_id()

    args = parse_args(argv)
    if args.batch_size <= 0:
        raise SystemExit("--batch-size 必须大于 0")

    store = MilvusVectorStore(
        uri=settings.milvus_uri,
        collection_name=settings.milvus_collection,
    )
    expr = 'chunk_id != ""'
    if args.doc_id:
        expr = f'doc_id == "{args.doc_id}"'

    rows = store.query_rows(expr, ["*"], limit=args.limit)
    if not rows:
        logger.warning("没有找到待回填的切片", expr=expr)
        return 1
    logger.info("读取待回填切片", count=len(rows), expr=expr)

    embedder = get_embedder(settings)
    texts = [str(row.get("text", "")) for row in rows]
    sparse_vectors: list[dict[int, float]] = []
    for start in range(0, len(texts), args.batch_size):
        batch = texts[start : start + args.batch_size]
        embedding = embedder.embed_documents(batch, with_sparse=True)
        if embedding.sparse_vectors is None:
            raise SystemExit("嵌入器未返回稀疏向量")
        sparse_vectors.extend(embedding.sparse_vectors)
        logger.info(
            "向量化进度",
            done=min(start + len(batch), len(texts)),
            total=len(texts),
        )

    if len(sparse_vectors) != len(rows):
        raise SystemExit(
            f"稀疏向量数量与切片数量不一致：{len(sparse_vectors)} != {len(rows)}"
        )

    empty = sum(1 for vector in sparse_vectors if not vector)
    total_terms = sum(len(vector) for vector in sparse_vectors)
    logger.info(
        "稀疏向量统计",
        chunks=len(rows),
        empty=empty,
        total_terms=total_terms,
        mean_terms=round(total_terms / len(rows), 1),
    )

    if args.dry_run:
        logger.info("试运行：跳过写回")
        return 0

    for row, sparse in zip(rows, sparse_vectors, strict=True):
        row["sparse_vector"] = sparse
    store.upsert_raw_rows(rows)
    store.flush()
    logger.info("稀疏向量回填完成", chunks=len(rows))

    # 写入后立刻做一次自检：用第一条切片的稀疏向量查自己，命中说明
    # 字段可检索；若这次查询为空，通常是 flush/索引问题而不是数据问题。
    probe = next(vector for vector in sparse_vectors if vector)
    hits = store.search_sparse(probe, 3)
    logger.info(
        "稀疏检索自检",
        hits=[hit.chunk_id for hit in hits],
        top_score=round(hits[0].score, 4) if hits else None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
