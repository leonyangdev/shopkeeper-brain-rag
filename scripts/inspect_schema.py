"""检查 Milvus collection 的 schema 与阶段 1 验收项。

职责：输出字段清单，并验证预留字段、索引、产品型号过滤与软删除过滤是否就绪。

在分层中的位置：脚本入口。直接使用 pymilvus 客户端，刻意不经过存储层 ——
本脚本的目的就是检查存储层建出来的东西是否正确，绕开封装才能看到真实 schema。

用法：
    # 检查默认 collection 的字段、索引、型号过滤与软删除状态
    uv run python scripts/inspect_schema.py
    # 检查指定 collection（多套索引并排对比时用）
    uv run python scripts/inspect_schema.py --collection shopkeeper_brain_chunks
"""

import argparse
import sys

from pymilvus import MilvusClient

from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

# 阶段 1 必须存在的字段。缺失任何一项都意味着后续阶段要重建 collection。
REQUIRED_FIELDS = {
    "chunk_id",
    "doc_id",
    "chunk_index",
    "text",
    "file_name",
    "page_no",
    "page_range",
    "heading_path",
    "section_type",
    "char_count",
    "token_count",
    "parent_chunk_id",
    "chunk_level",
    "summary",
    "keywords",
    "entity_ids",
    "tenant_id",
    "is_active",
    "created_at",
    "extra",
    "file_hash",
    "product_models",
    "brand",
    "product_line",
    "category",
    "doc_type",
    "language",
    "doc_version",
    "dense_vector",
    "sparse_vector",
}

# 验收用的型号。它们来自 6 组同内容文档中的第一组。
ACCEPTANCE_MODELS = ("G540", "S520 Gen2", "S540")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="检查 Milvus schema 与索引状态")
    parser.add_argument(
        "--collection",
        default=None,
        help="collection 名称，默认取 MILVUS_COLLECTION",
    )
    return parser.parse_args(argv)


def _field_type_name(field: dict) -> str:
    """把字段类型转成可读名称。"""
    data_type = field.get("type")
    name = getattr(data_type, "name", None)
    if name:
        return str(name)
    return str(data_type).replace("DataType.", "")


def main(argv: list[str] | None = None) -> int:
    """入口。

    Returns:
        进程退出码。schema 缺失关键字段时返回 1。
    """
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    args = parse_args(argv)
    collection = args.collection or settings.milvus_collection

    client = MilvusClient(uri=settings.milvus_uri)
    try:
        if not client.has_collection(collection):
            logger.error(
                "collection 不存在，请先运行 scripts/ingest.py",
                collection=collection,
            )
            return 1

        description = client.describe_collection(collection)
        fields = description.get("fields", [])
        field_names = {field["name"] for field in fields}
        logger.info(
            "字段清单",
            collection=collection,
            count=len(fields),
            fields=[
                {
                    "name": field["name"],
                    "type": _field_type_name(field),
                    "primary": bool(field.get("is_primary")),
                }
                for field in fields
            ],
        )

        missing = REQUIRED_FIELDS - field_names
        if missing:
            logger.error("缺少必需字段", missing=sorted(missing))
            return 1
        logger.info("预留字段齐全", reserved=["sparse_vector", "entity_ids", "extra"])

        indexes = client.list_indexes(collection)
        index_details = []
        for index_name in indexes:
            detail = client.describe_index(collection, index_name)
            index_details.append(
                {
                    "field": detail.get("field_name"),
                    "type": detail.get("index_type"),
                    "metric": detail.get("metric_type"),
                }
            )
        logger.info("索引清单", indexes=index_details)
        indexed_fields = {item["field"] for item in index_details}
        if "tenant_id" not in indexed_fields:
            logger.error("tenant_id 缺少索引，多租户过滤会全表扫描")
            return 1

        total = _count(client, collection, 'chunk_id != ""')
        active = _count(client, collection, "is_active == true")
        logger.info("数据量", total_chunks=total, active_chunks=active)

        doc_rows = client.query(
            collection_name=collection,
            filter='chunk_id != ""',
            output_fields=["doc_id"],
            limit=16384,
        )
        logger.info("文档数", documents=len({row["doc_id"] for row in doc_rows}))

        samples = client.query(
            collection_name=collection,
            filter='chunk_id != ""',
            output_fields=[
                "chunk_id",
                "doc_id",
                "file_name",
                "page_no",
                "heading_path",
                "chunk_index",
                "text",
            ],
            limit=5,
        )
        logger.info(
            "抽样切片",
            samples=[
                {
                    "chunk_id": row["chunk_id"],
                    "file": row.get("file_name"),
                    "page_no": row.get("page_no"),
                    "chunk_index": row.get("chunk_index"),
                    "heading_path": row.get("heading_path"),
                    "text_head": str(row.get("text", ""))[:40],
                }
                for row in samples
            ],
        )

        for model in ACCEPTANCE_MODELS:
            count = _count(
                client,
                collection,
                f'ARRAY_CONTAINS(product_models, "{model}")',
            )
            logger.info("型号过滤", model=model, chunks=count)
            if count == 0:
                logger.error(
                    "型号过滤无命中，product_models 元数据可能缺失", model=model
                )
                return 1

        logger.info("schema 检查通过")
        return 0
    finally:
        client.close()


def _count(client: MilvusClient, collection: str, expr: str) -> int:
    """执行 count 查询。

    Args:
        client: Milvus 客户端。
        collection: collection 名。
        expr: 过滤表达式。

    Returns:
        数量。
    """
    rows = client.query(
        collection_name=collection,
        filter=expr,
        output_fields=["count(*)"],
    )
    if not rows:
        return 0
    return int(rows[0].get("count(*)", 0))


if __name__ == "__main__":
    sys.exit(main())
