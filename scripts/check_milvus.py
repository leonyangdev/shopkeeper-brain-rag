"""校验 Milvus 连通性与稀疏向量支持。

职责：确认 Milvus 可连接，并且同时支持稠密向量与稀疏向量检索。

在分层中的位置：脚本入口，只依赖基础层（配置、常量、日志），刻意不经过
存储层 —— 要验证的是 Milvus 的原生能力，绕开封装才能看到真实行为。

用法：
    # 创建临时探针 collection，验证稠密/稀疏检索后立即删除，不碰正式数据
    uv run python scripts/check_milvus.py

为什么必须在阶段 0 就验证稀疏向量：
本项目用 BGE-M3 一个模型同时产出稠密与稀疏向量，省掉了独立 BM25 组件。
这个方案成立的前提是 Milvus 的 SPARSE_FLOAT_VECTOR 能正常建索引并检索。
若该能力不可用，架构就要退回「稠密 + 应用层 BM25」的两套召回，
影响范围覆盖存储、检索、融合三层的设计。因此这是阶段 0 的阻塞项，
不能等到阶段 3 才发现。

脚本使用独立的探针 collection，验证完成后立即删除，
不碰正式 collection，也不会影响已有数据。
"""

import sys

from pymilvus import DataType, MilvusClient

from shopkeeper_brain.config.constants import EMBEDDING_DIM
from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

PROBE_COLLECTION = "shopkeeper_brain_schema_probe"


def _build_probe_schema() -> object:
    """构造探针 collection 的 schema。

    字段选取覆盖阶段 1 将要建的全部关键类型：主键、稠密向量、稀疏向量、
    标量过滤字段。这样验证通过就等于确认「正式 schema 能建起来」。

    Returns:
        Milvus 的 CollectionSchema。
    """
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(
        field_name="chunk_id",
        datatype=DataType.VARCHAR,
        is_primary=True,
        max_length=64,
    )
    schema.add_field(field_name="doc_id", datatype=DataType.VARCHAR, max_length=64)
    schema.add_field(field_name="page_no", datatype=DataType.INT32)
    schema.add_field(
        field_name="dense_vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=EMBEDDING_DIM,
    )
    # 稀疏向量不需要声明维度：它按 token id 稀疏存储，
    # 词表大小由写入时的最大 key 决定。这是与稠密向量最大的结构差异。
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field(
        field_name="entity_ids",
        datatype=DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_capacity=64,
        max_length=64,
    )
    return schema


def _build_index_params() -> object:
    """构造索引参数。

    稠密向量用 AUTOINDEX + COSINE：BGE-M3 的向量已归一化，
    余弦相似度是官方推荐的度量方式。
    稀疏向量用 SPARSE_INVERTED_INDEX + IP：稀疏向量的分值本身就是
    权重乘积和，内积（IP）才是有意义的度量，用余弦会引入额外归一化。
    """
    index_params = MilvusClient.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
    )
    return index_params


def _top1_identity(hit: dict) -> str:
    """从检索命中中取出可读标识。

    为什么不直接取 `hit["id"]`：MilvusClient 的命中结构会随版本变化 ——
    主键字段名不是 `id` 时，某些版本只把主键放进 `entity` 而不额外给出 `id`。
    这里做兜底，避免校验脚本因为返回结构细节而误报「检索失败」，
    掩盖真正要验证的结论（稀疏向量能不能检索）。
    """
    entity = hit.get("entity") or {}
    if "chunk_id" in entity:
        return str(entity["chunk_id"])
    return str(hit.get("id", "<unknown>"))


def main() -> int:
    """入口。

    Returns:
        进程退出码，0 表示全部校验通过。
    """
    settings = get_settings()
    configure_logging(settings.log_level)

    logger.info("连接 Milvus", uri=settings.milvus_uri)
    client = MilvusClient(uri=settings.milvus_uri)

    try:
        if client.has_collection(PROBE_COLLECTION):
            # 上次运行异常退出可能留下探针，先清掉保证本次从干净状态开始
            client.drop_collection(PROBE_COLLECTION)

        client.create_collection(
            collection_name=PROBE_COLLECTION,
            schema=_build_probe_schema(),
            index_params=_build_index_params(),
        )
        logger.info("探针 collection 创建成功", collection=PROBE_COLLECTION)

        vector = [0.01 * (index % 10) for index in range(EMBEDDING_DIM)]
        # 稀疏向量用字典表达：key 是 token id，value 是权重
        sparse = {11: 0.7, 457: 0.3, 2048: 0.9}
        client.insert(
            collection_name=PROBE_COLLECTION,
            data=[
                {
                    "chunk_id": "probe_c0000",
                    "doc_id": "probe_doc",
                    "page_no": 1,
                    "dense_vector": vector,
                    "sparse_vector": sparse,
                    "entity_ids": [],
                }
            ],
        )
        logger.info("写入成功", dense_dim=EMBEDDING_DIM, sparse_terms=len(sparse))

        # 插入后必须 flush：Milvus 的数据先进入可变的增长段，只有被 flush
        # 并封装成密封段后才对检索可见。不 flush 直接 search 会得到空结果，
        # 这不是故障，而是其存储与索引分离的固有行为。
        client.flush(collection_name=PROBE_COLLECTION)
        logger.info("数据已 flush，对检索可见")

        dense_hits = client.search(
            collection_name=PROBE_COLLECTION,
            data=[vector],
            anns_field="dense_vector",
            limit=1,
            output_fields=["chunk_id"],
        )
        if not dense_hits or not dense_hits[0]:
            logger.error("稠密向量检索无结果")
            return 1
        logger.info(
            "稠密向量检索正常",
            top1=_top1_identity(dense_hits[0][0]),
            score=round(dense_hits[0][0]["distance"], 4),
        )

        sparse_hits = client.search(
            collection_name=PROBE_COLLECTION,
            data=[{11: 0.7, 457: 0.3}],
            anns_field="sparse_vector",
            limit=1,
            output_fields=["chunk_id"],
        )
        if not sparse_hits or not sparse_hits[0]:
            logger.error(
                "稀疏向量检索无结果。若 Milvus 版本不支持 SPARSE_FLOAT_VECTOR，"
                "需回退到应用层 BM25 方案。"
            )
            return 1
        logger.info(
            "稀疏向量检索正常",
            top1=_top1_identity(sparse_hits[0][0]),
            score=round(sparse_hits[0][0]["distance"], 4),
        )

        logger.info("Milvus 校验全部通过", uri=settings.milvus_uri)
        return 0
    finally:
        # 无论成功失败都清理探针，避免污染正式库。
        # 用 try/except 包住：连接已断开时 drop 会抛错，不应掩盖上面的真实结论。
        try:
            if client.has_collection(PROBE_COLLECTION):
                client.drop_collection(PROBE_COLLECTION)
                logger.info("探针 collection 已清理")
        except Exception as error:
            logger.warning("清理探针 collection 失败", error=str(error))
        client.close()


if __name__ == "__main__":
    sys.exit(main())
