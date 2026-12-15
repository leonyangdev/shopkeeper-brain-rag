"""Milvus 向量存储实现。

职责：封装 collection 建表、upsert、软删除、稠密/稀疏检索与原始行查询。

在分层中的位置：能力层 storage 的具体实现，实现 `BaseVectorStore` 契约。

设计要点：
- **schema 必须一次建齐**：Milvus 新增字段需要重建 collection 并重灌全部数据。
  因此 `sparse_vector`、`entity_ids`、`parent_chunk_id`、`extra` 等后续阶段
  才会用到的字段在阶段 1 就建好，写入默认值；`sparse_vector` 从阶段 3 起正式填充。
- **文档级字段冗余到切片行**：检索时的标量过滤只能作用于当前 collection。
  把 `product_models`、`brand`、`doc_type` 等冗余到每个切片行，才能实现
  「在 G540 的手册里找内存安装」这类组合过滤。这是向量库的常规去规范化。
- **`is_active` 与 `tenant_id` 在存储层强制过滤**：软删除与多租户隔离不能
  依赖调用方自觉。`search_dense` 默认只返回当前租户、未删除的切片，
  需要看历史数据时显式传 `include_inactive=True`。
- **向量写入后必须 flush 才对检索可见**：Milvus 的数据先进入可增长的段，
  flush 并封段后才建立索引。这不是性能选项，而是可见性语义 —— 不 flush
  直接搜索会返回空结果，且不会报错。
- **时间字段用 INT64 存 Unix 毫秒**：Milvus 没有 datetime 类型。存毫秒而非
  秒，是为了在「同一秒内导入多份文档」时仍能正确排序。
"""

import json
import os
from datetime import UTC, datetime
from enum import Enum

from pymilvus import DataType, MilvusClient

from shopkeeper_brain.config.constants import (
    CHUNK_ENTITY_ID_MAX_BYTES,
    CHUNK_ENTITY_IDS_CAPACITY,
    EMBEDDING_DIM,
    FIELD_BRAND,
    FIELD_CATEGORY,
    FIELD_CHAR_COUNT,
    FIELD_CHUNK_ID,
    FIELD_CHUNK_INDEX,
    FIELD_CHUNK_LEVEL,
    FIELD_CREATED_AT,
    FIELD_DENSE_VECTOR,
    FIELD_DOC_ID,
    FIELD_DOC_TYPE,
    FIELD_DOC_VERSION,
    FIELD_ENTITY_IDS,
    FIELD_EXTRA,
    FIELD_FILE_HASH,
    FIELD_FILE_NAME,
    FIELD_HEADING_PATH,
    FIELD_IS_ACTIVE,
    FIELD_KEYWORDS,
    FIELD_LANGUAGE,
    FIELD_PAGE_NO,
    FIELD_PAGE_RANGE,
    FIELD_PARENT_CHUNK_ID,
    FIELD_PRODUCT_LINE,
    FIELD_PRODUCT_MODELS,
    FIELD_SECTION_TYPE,
    FIELD_SPARSE_VECTOR,
    FIELD_SUMMARY,
    FIELD_TENANT_ID,
    FIELD_TEXT,
    FIELD_TOKEN_COUNT,
)
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import ChunkLevel, RecallSource, SectionType
from shopkeeper_brain.core.product_scope import ProductScope, matching_product_ids
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.exceptions import StorageError
from shopkeeper_brain.storage.base import BaseVectorStore, ChunkRecord, DocumentRecord
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 单次 upsert 的记录数。Milvus 对单请求体积有上限，过大请求会超时；
# 256 条 × 1024 维 float 约 1 MB，是稳妥的批量。
_UPSERT_BATCH_SIZE = 256

# 全量查询切片的单次上限。Milvus 单次 query 的 limit 最大为 16384，
# 当前语料约 2600 条切片，远低于该值。若未来超过，需要改用分页查询。
_QUERY_ALL_LIMIT = 16384

# 检索时需要的标量字段（不含向量）。显式列出而不是用 `*`，
# 避免把 1024 维向量也拉回客户端，浪费带宽与内存。
_OUTPUT_FIELDS = [
    FIELD_CHUNK_ID,
    FIELD_DOC_ID,
    FIELD_CHUNK_INDEX,
    FIELD_TEXT,
    FIELD_FILE_NAME,
    FIELD_PAGE_NO,
    FIELD_PAGE_RANGE,
    FIELD_HEADING_PATH,
    FIELD_SECTION_TYPE,
    FIELD_CHAR_COUNT,
    FIELD_TOKEN_COUNT,
    FIELD_PARENT_CHUNK_ID,
    FIELD_CHUNK_LEVEL,
    FIELD_SUMMARY,
    FIELD_KEYWORDS,
    FIELD_ENTITY_IDS,
    FIELD_TENANT_ID,
    FIELD_IS_ACTIVE,
    FIELD_CREATED_AT,
    FIELD_EXTRA,
    FIELD_BRAND,
    FIELD_PRODUCT_LINE,
    FIELD_PRODUCT_MODELS,
    FIELD_CATEGORY,
    FIELD_DOC_TYPE,
    FIELD_LANGUAGE,
    FIELD_DOC_VERSION,
    FIELD_FILE_HASH,
]

# schema 全部字段名，用于软删除时回写行前剔除客户端附加键。
_SCHEMA_FIELDS = frozenset([*_OUTPUT_FIELDS, FIELD_DENSE_VECTOR, FIELD_SPARSE_VECTOR])


class MilvusVectorStore(BaseVectorStore):
    """基于 Milvus 的向量存储。"""

    def __init__(
        self,
        uri: str,
        collection_name: str,
        dimension: int = EMBEDDING_DIM,
        search_ef: int = 512,
    ):
        """初始化并建立连接。

        Args:
            uri: Milvus 连接地址，如 `http://localhost:19530`。
            collection_name: collection 名称。
            dimension: 稠密向量维度。由嵌入模型决定，换模型必须重建 collection。
            search_ef: 稠密 HNSW 检索的 ef。越大越接近精确检索，召回越稳定。
        """
        self._collection = collection_name
        self._dimension = dimension
        self._search_ef = search_ef
        # gRPC 会读取 http_proxy / https_proxy，即使 NO_PROXY 已包含 localhost
        # 也可能把本机 Milvus 请求转给代理。典型故障是：用户开过代理后代理进程
        # 退出，Milvus 容器健康但连接报 "illegal connection params or server
        # unavailable"。这里只对本机回环地址绕过代理，远程 Milvus 仍走用户配置。
        os.environ.setdefault("no_grpc_proxy", "localhost,127.0.0.1,::1")
        try:
            self._client = MilvusClient(uri=uri)
        except Exception as error:
            raise StorageError(f"连接 Milvus 失败：{uri}（{error}）") from error

    def ensure_collection(self, *, recreate: bool = False) -> None:
        """确保 collection 存在。"""
        try:
            exists = self._client.has_collection(self._collection)
            if exists and recreate:
                self._client.drop_collection(self._collection)
                logger.info("已删除旧 collection", collection=self._collection)
                exists = False
            if not exists:
                self._client.create_collection(
                    collection_name=self._collection,
                    schema=self._build_schema(),
                    index_params=self._build_index_params(),
                )
                logger.info("collection 创建完成", collection=self._collection)
            # create_collection 带 index_params 时通常会自动 load，
            # 重复 load 是幂等操作，显式调用保证检索可用。
            self._client.load_collection(self._collection)
        except Exception as error:
            raise StorageError(f"初始化 collection 失败：{error}") from error

    def _build_schema(self) -> object:
        """构造 collection schema。

        Returns:
            Milvus CollectionSchema。
        """
        schema = MilvusClient.create_schema(
            auto_id=False,
            enable_dynamic_field=False,
        )
        # ── 身份 ──
        schema.add_field(
            FIELD_CHUNK_ID, DataType.VARCHAR, is_primary=True, max_length=64
        )
        schema.add_field(FIELD_DOC_ID, DataType.VARCHAR, max_length=64)
        schema.add_field(FIELD_CHUNK_INDEX, DataType.INT32)

        # ── 内容与结构 ──
        schema.add_field(FIELD_TEXT, DataType.VARCHAR, max_length=8192)
        schema.add_field(FIELD_FILE_NAME, DataType.VARCHAR, max_length=512)
        schema.add_field(FIELD_PAGE_NO, DataType.INT32)
        schema.add_field(
            FIELD_PAGE_RANGE,
            DataType.ARRAY,
            element_type=DataType.INT32,
            max_capacity=64,
        )
        schema.add_field(FIELD_HEADING_PATH, DataType.VARCHAR, max_length=1024)
        schema.add_field(FIELD_SECTION_TYPE, DataType.VARCHAR, max_length=32)
        schema.add_field(FIELD_CHAR_COUNT, DataType.INT32)
        schema.add_field(FIELD_TOKEN_COUNT, DataType.INT32)

        # ── 父子（阶段 5 Small-to-Big 预留） ──
        schema.add_field(FIELD_PARENT_CHUNK_ID, DataType.VARCHAR, max_length=64)
        schema.add_field(FIELD_CHUNK_LEVEL, DataType.VARCHAR, max_length=16)

        # ── 语义（阶段 5 预留） ──
        schema.add_field(FIELD_SUMMARY, DataType.VARCHAR, max_length=1024)
        schema.add_field(
            FIELD_KEYWORDS,
            DataType.ARRAY,
            element_type=DataType.VARCHAR,
            max_capacity=32,
            max_length=128,
        )
        # 阶段 1 恒写空数组；阶段 5 写入实体 ID 后用于图谱过滤。
        schema.add_field(
            FIELD_ENTITY_IDS,
            DataType.ARRAY,
            element_type=DataType.VARCHAR,
            max_capacity=CHUNK_ENTITY_IDS_CAPACITY,
            max_length=CHUNK_ENTITY_ID_MAX_BYTES,
        )

        # ── 权限与生命周期 ──
        schema.add_field(FIELD_TENANT_ID, DataType.VARCHAR, max_length=64)
        schema.add_field(FIELD_IS_ACTIVE, DataType.BOOL)
        schema.add_field(FIELD_CREATED_AT, DataType.INT64)
        schema.add_field(FIELD_EXTRA, DataType.JSON)

        # ── 文档级冗余字段（检索过滤用） ──
        schema.add_field(FIELD_FILE_HASH, DataType.VARCHAR, max_length=64)
        schema.add_field(
            FIELD_PRODUCT_MODELS,
            DataType.ARRAY,
            element_type=DataType.VARCHAR,
            max_capacity=32,
            max_length=128,
        )
        schema.add_field(FIELD_BRAND, DataType.VARCHAR, max_length=64)
        schema.add_field(FIELD_PRODUCT_LINE, DataType.VARCHAR, max_length=64)
        schema.add_field(FIELD_CATEGORY, DataType.VARCHAR, max_length=32)
        schema.add_field(FIELD_DOC_TYPE, DataType.VARCHAR, max_length=32)
        schema.add_field(FIELD_LANGUAGE, DataType.VARCHAR, max_length=16)
        schema.add_field(FIELD_DOC_VERSION, DataType.VARCHAR, max_length=128)

        # ── 向量 ──
        schema.add_field(FIELD_DENSE_VECTOR, DataType.FLOAT_VECTOR, dim=self._dimension)
        schema.add_field(FIELD_SPARSE_VECTOR, DataType.SPARSE_FLOAT_VECTOR)
        return schema

    @staticmethod
    def _build_index_params() -> object:
        """构造索引参数。

        稠密向量用 AUTOINDEX + COSINE（BGE-M3 已归一化）；
        稀疏向量用倒排索引 + IP（稀疏权重求和的语义）。

        标量字段中，`tenant_id`、`is_active`、`doc_id`、`product_models`
        是高频过滤条件，建 INVERTED 索引。Milvus 的标量过滤没有索引时会
        全表扫描，多租户场景下这是致命的。
        """
        index_params = MilvusClient.prepare_index_params()
        index_params.add_index(
            field_name=FIELD_DENSE_VECTOR,
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        index_params.add_index(
            field_name=FIELD_SPARSE_VECTOR,
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
        )
        for field_name in (
            FIELD_DOC_ID,
            FIELD_TENANT_ID,
            FIELD_IS_ACTIVE,
            FIELD_PRODUCT_MODELS,
        ):
            index_params.add_index(field_name=field_name, index_type="INVERTED")
        return index_params

    def upsert(self, records: list[ChunkRecord]) -> None:
        """写入切片记录。"""
        if not records:
            return
        rows = [self._record_to_row(record) for record in records]
        try:
            for start in range(0, len(rows), _UPSERT_BATCH_SIZE):
                batch = rows[start : start + _UPSERT_BATCH_SIZE]
                self._client.upsert(collection_name=self._collection, data=batch)
        except Exception as error:
            raise StorageError(f"写入 Milvus 失败：{error}") from error

    def upsert_raw_rows(self, rows: list[dict]) -> None:
        """按主键覆盖写入完整行。

        仅供维护脚本使用（如为已有数据回填稀疏向量）。业务写入必须走
        `upsert`，因为那里会做领域模型到 schema 的映射与类型校验；
        直接写原始字典一旦漏字段，Milvus 可能静默写入默认值而不是报错。

        Args:
            rows: 完整行列表，键必须是 schema 字段。schema 之外的键会被剔除。
        """
        if not rows:
            return
        sanitized = [
            {key: value for key, value in row.items() if key in _SCHEMA_FIELDS}
            for row in rows
        ]
        try:
            for start in range(0, len(sanitized), _UPSERT_BATCH_SIZE):
                batch = sanitized[start : start + _UPSERT_BATCH_SIZE]
                self._client.upsert(collection_name=self._collection, data=batch)
        except Exception as error:
            raise StorageError(f"回填写入 Milvus 失败：{error}") from error

    def delete_by_document(self, doc_id: str) -> None:
        """物理删除文档的全部切片。"""
        try:
            self._client.delete(
                collection_name=self._collection,
                filter=f"{FIELD_DOC_ID} == {json.dumps(doc_id)}",
            )
            self._client.flush(self._collection)
        except Exception as error:
            raise StorageError(f"删除文档切片失败：{doc_id}（{error}）") from error

    def set_document_active(self, doc_id: str, *, active: bool) -> None:
        """软删除/恢复文档。"""
        try:
            rows = self._client.query(
                collection_name=self._collection,
                filter=f"{FIELD_DOC_ID} == {json.dumps(doc_id)}",
                # 软删除需要回写整行（Milvus 没有 UPDATE），因此必须取回向量。
                output_fields=["*"],
            )
            if not rows:
                logger.warning("软删除未命中任何切片", doc_id=doc_id)
                return
            updated: list[dict] = []
            for row in rows:
                # 客户端可能附加 schema 之外的键（如 `id`），回写前剔除，
                # 否则 upsert 会因未知字段失败。
                payload = {
                    key: value for key, value in row.items() if key in _SCHEMA_FIELDS
                }
                payload[FIELD_IS_ACTIVE] = active
                updated.append(payload)
            self._client.upsert(collection_name=self._collection, data=updated)
            self._client.flush(self._collection)
            logger.info(
                "文档软删除状态已更新",
                doc_id=doc_id,
                active=active,
                chunks=len(updated),
            )
        except Exception as error:
            raise StorageError(f"更新文档状态失败：{doc_id}（{error}）") from error

    def flush(self) -> None:
        """持久化写入，使数据对检索可见。"""
        try:
            self._client.flush(self._collection)
        except Exception as error:
            raise StorageError(f"flush 失败：{error}") from error

    def count_chunks(self, expr: str | None = None) -> int:
        """统计切片数量。"""
        try:
            rows = self._client.query(
                collection_name=self._collection,
                filter=expr or f'{FIELD_CHUNK_ID} != ""',
                output_fields=["count(*)"],
            )
        except Exception as error:
            raise StorageError(f"统计切片数量失败：{error}") from error
        if not rows:
            return 0
        return int(rows[0].get("count(*)", 0))

    def list_documents(self) -> list[DocumentRecord]:
        """聚合出全部文档摘要。

        一次查询拉取全部切片的标量字段，在 Python 端按 doc_id 分组。
        之所以不在 Milvus 里做 group by：不同版本的聚合能力与语法不稳定，
        而当前数据量下客户端聚合的延迟可以忽略，换来的是可读与可测试。
        """
        try:
            rows = self._client.query(
                collection_name=self._collection,
                filter=f'{FIELD_CHUNK_ID} != ""',
                output_fields=[
                    FIELD_DOC_ID,
                    FIELD_FILE_NAME,
                    FIELD_PRODUCT_MODELS,
                    FIELD_BRAND,
                    FIELD_PRODUCT_LINE,
                    FIELD_CATEGORY,
                    FIELD_DOC_TYPE,
                    FIELD_IS_ACTIVE,
                ],
                limit=_QUERY_ALL_LIMIT,
            )
        except Exception as error:
            raise StorageError(f"聚合文档列表失败：{error}") from error

        grouped: dict[str, dict[str, object]] = {}
        for row in rows:
            doc_id = str(row.get(FIELD_DOC_ID, ""))
            if not doc_id:
                continue
            entry = grouped.setdefault(
                doc_id,
                {
                    "file_names": set(),
                    "product_models": set(),
                    "brand": "",
                    "product_line": "",
                    "category": "",
                    "doc_type": "",
                    "chunk_count": 0,
                    "is_active": False,
                },
            )
            if file_name := str(row.get(FIELD_FILE_NAME, "")):
                file_names = entry["file_names"]
                assert isinstance(file_names, set)
                file_names.add(file_name)
            models = entry["product_models"]
            assert isinstance(models, set)
            models.update(str(value) for value in row.get(FIELD_PRODUCT_MODELS) or ())
            for field_name, field_key in (
                (FIELD_BRAND, "brand"),
                (FIELD_PRODUCT_LINE, "product_line"),
                (FIELD_CATEGORY, "category"),
                (FIELD_DOC_TYPE, "doc_type"),
            ):
                if not entry[field_key]:
                    entry[field_key] = str(row.get(field_name, ""))
            entry["chunk_count"] = int(entry["chunk_count"]) + 1
            entry["is_active"] = bool(entry["is_active"]) or bool(
                row.get(FIELD_IS_ACTIVE, True)
            )

        documents = [
            DocumentRecord(
                doc_id=doc_id,
                file_names=tuple(sorted(entry["file_names"])),
                product_models=tuple(sorted(entry["product_models"])),
                brand=str(entry["brand"]),
                product_line=str(entry["product_line"]),
                category=str(entry["category"]),
                doc_type=str(entry["doc_type"]),
                chunk_count=int(entry["chunk_count"]),
                is_active=bool(entry["is_active"]),
            )
            for doc_id, entry in grouped.items()
        ]
        documents.sort(
            key=lambda document: (
                document.file_names[0] if document.file_names else "",
                document.doc_id,
            )
        )
        return documents

    def resolve_product_scope(
        self, question: str, *, tenant_id: str | None = None
    ) -> ProductScope | None:
        """从可用手册中匹配型号，供三路召回共享同一文档范围。

        Args:
            question: 用户原始问题，避免将改写模型补出的型号当成用户约束。
            tenant_id: 当前租户，只允许从其可见文档推导范围。

        Returns:
            命中手册的并集。无法确定型号时返回 None，保留原始召回。

        Raises:
            StorageError: 无法读取手册目录。
        """
        if not question.strip():
            return None
        # 文档级元数据在每个切片中相同。每份手册只读第一块即可拿到全部
        # 别名和封面实体，且不会把正文里偶然提及的其他产品当作主型号。
        rows = self.query_rows(
            self._build_filter(
                tenant_id=tenant_id,
                expr=f"{FIELD_CHUNK_INDEX} == 0",
                include_inactive=False,
            ),
            [FIELD_DOC_ID, FIELD_PRODUCT_MODELS, FIELD_ENTITY_IDS, FIELD_FILE_NAME],
            limit=_QUERY_ALL_LIMIT,
        )
        # 目录可能截断时宁可保留全范围，否则会静默排除同型号的其他手册。
        if len(rows) >= _QUERY_ALL_LIMIT:
            return None
        documents: set[str] = set()
        products: set[str] = set()
        for row in rows:
            anchors = matching_product_ids(
                question,
                tuple(row.get(FIELD_PRODUCT_MODELS) or ()),
                tuple(row.get(FIELD_ENTITY_IDS) or ()),
                str(row.get(FIELD_FILE_NAME) or ""),
            )
            if anchors is not None and row.get(FIELD_DOC_ID):
                documents.add(str(row[FIELD_DOC_ID]))
                products.update(anchors)
        if not documents:
            return None
        doc_ids = tuple(sorted(documents))
        return ProductScope(
            doc_ids,
            tuple(sorted(products)),
            f"{FIELD_DOC_ID} in {json.dumps(doc_ids)}",
        )

    def count_document_chunks(self, doc_id: str) -> int:
        """统计某文档的切片数。"""
        return self.count_chunks(f"{FIELD_DOC_ID} == {json.dumps(doc_id)}")

    def search_dense(
        self,
        vector: tuple[float, ...],
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        include_inactive: bool = False,
    ) -> list[RetrievedChunk]:
        """稠密向量检索。"""
        return self._search(
            [list(vector)],
            anns_field=FIELD_DENSE_VECTOR,
            metric_type="COSINE",
            source=RecallSource.DENSE,
            top_k=top_k,
            tenant_id=tenant_id,
            expr=expr,
            include_inactive=include_inactive,
        )

    def search_sparse(
        self,
        vector: dict[int, float],
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        include_inactive: bool = False,
    ) -> list[RetrievedChunk]:
        """稀疏向量检索。

        为什么空字典直接返回：Milvus 对空稀疏向量的检索要么报错，要么
        返回距离为 0 的全量结果，两者都不是调用方想要的「没有有效词项」。
        在存储层拦截，调用方只需要处理空列表这一种情况。
        """
        if not vector:
            return []
        return self._search(
            [dict(vector)],
            anns_field=FIELD_SPARSE_VECTOR,
            metric_type="IP",
            source=RecallSource.SPARSE,
            top_k=top_k,
            tenant_id=tenant_id,
            expr=expr,
            include_inactive=include_inactive,
        )

    def _search(
        self,
        data: list[list[float]] | list[dict[int, float]],
        *,
        anns_field: str,
        metric_type: str,
        source: RecallSource,
        top_k: int,
        tenant_id: str | None,
        expr: str | None,
        include_inactive: bool,
    ) -> list[RetrievedChunk]:
        """执行一次向量检索并把命中转换成领域对象。

        Args:
            data: 查询向量。稠密是 `[list[float]]`，稀疏是 `[dict[int, float]]`。
            anns_field: 向量字段名。
            metric_type: 度量方式。
            source: 命中结果的来源标记，决定返回值里的 `RecallSource`。
            top_k: 返回数量。
            tenant_id: 租户过滤。
            expr: 额外标量过滤。
            include_inactive: 是否包含已软删除切片。

        Returns:
            按分数降序的召回结果。

        Raises:
            StorageError: Milvus 检索失败。
        """
        if top_k <= 0:
            return []
        filter_expr = self._build_filter(
            tenant_id=tenant_id,
            expr=expr,
            include_inactive=include_inactive,
        )
        search_params: dict[str, object] = {"metric_type": metric_type}
        if metric_type == "COSINE":
            # HNSW 的 ef 只在查询时生效，不需要重建索引。数据量大时应按
            # 延迟预算调低；当前 2592 条切片，ef=512 基本等价于精确检索。
            search_params["params"] = {"ef": self._search_ef}
        search_kwargs: dict[str, object] = {
            "collection_name": self._collection,
            "data": data,
            "anns_field": anns_field,
            "search_params": search_params,
            "limit": top_k,
            "output_fields": _OUTPUT_FIELDS,
        }
        if filter_expr:
            search_kwargs["filter"] = filter_expr

        try:
            results = self._client.search(**search_kwargs)
        except Exception as error:
            raise StorageError(f"{anns_field} 检索失败：{error}") from error

        hits = results[0] if results else []
        retrieved: list[RetrievedChunk] = []
        for rank, hit in enumerate(hits, start=1):
            # 不同 pymilvus 版本的命中结构略有差异：字段可能平铺在 hit 上，
            # 也可能收在 `entity` 里。两者都兼容，避免升级客户端后检索静默为空。
            entity = hit.get("entity") or hit
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(entity[FIELD_CHUNK_ID]),
                    text=str(entity.get(FIELD_TEXT, "")),
                    score=float(hit.get("distance", 0.0)),
                    source=source,
                    metadata=self._row_to_metadata(entity),
                    rank=rank,
                )
            )
        return retrieved

    def search_by_entity_ids(
        self,
        entity_ids: list[str],
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        include_inactive: bool = False,
    ) -> list[RetrievedChunk]:
        """按实体 ID 反查切片。

        Milvus 的 `ARRAY_CONTAINS` 支持对 ARRAY<VARCHAR> 字段做成员判断。
        多个实体之间用 OR 组合，再与租户、软删除条件做 AND —— 必须把
        OR 子表达式整体加括号，否则 `a or b and c` 会被解析成
        `a or (b and c)`，把其它租户的数据带出来。
        """
        if not entity_ids or top_k <= 0:
            return []
        entity_expr = " or ".join(
            f"ARRAY_CONTAINS({FIELD_ENTITY_IDS}, {json.dumps(entity_id)})"
            for entity_id in entity_ids
        )
        combined = f"({entity_expr})"
        if expr:
            combined = f"({combined}) and ({expr})"
        filter_expr = self._build_filter(
            tenant_id=tenant_id,
            expr=combined,
            include_inactive=include_inactive,
        )
        try:
            rows = self._client.query(
                collection_name=self._collection,
                filter=filter_expr,
                output_fields=_OUTPUT_FIELDS,
                limit=top_k,
            )
        except Exception as error:
            raise StorageError(f"按实体查询切片失败：{error}") from error

        return [
            RetrievedChunk(
                chunk_id=str(row[FIELD_CHUNK_ID]),
                text=str(row.get(FIELD_TEXT, "")),
                # 真实分数由图谱召回按关系链置信度赋值；这里留 0 表示
                # 「存储层不掌握相关性」，避免伪造一个看似可信的数字。
                score=0.0,
                source=RecallSource.GRAPH,
                metadata=self._row_to_metadata(row),
                rank=rank,
            )
            for rank, row in enumerate(rows, start=1)
        ]

    def query_rows(
        self,
        expr: str,
        output_fields: list[str],
        limit: int = 100,
    ) -> list[dict]:
        """按标量条件查询原始行。"""
        try:
            return list(
                self._client.query(
                    collection_name=self._collection,
                    filter=expr or f'{FIELD_CHUNK_ID} != ""',
                    output_fields=output_fields,
                    limit=limit,
                )
            )
        except Exception as error:
            raise StorageError(f"查询失败：{error}") from error

    def find_graph_evidence(
        self,
        *,
        doc_ids: tuple[str, ...] = (),
        chunk_ids: tuple[str, ...] = (),
        neighbors: tuple[tuple[str, int], ...] = (),
        limit: int,
        tenant_id: str | None = None,
        expr: str | None = None,
    ) -> list[RetrievedChunk]:
        """回查有图谱出处的正文，始终继承向量库的租户与活跃状态过滤。"""
        clauses = []
        if doc_ids:
            clauses.append(f"{FIELD_DOC_ID} in {json.dumps(doc_ids)}")
        if chunk_ids:
            clauses.append(f"{FIELD_CHUNK_ID} in {json.dumps(chunk_ids)}")
        clauses.extend(
            f"({FIELD_DOC_ID} == {json.dumps(doc_id)} and {FIELD_CHUNK_INDEX} == {index})"
            for doc_id, index in neighbors
        )
        if not clauses or limit <= 0:
            return []
        scope = f"({' or '.join(clauses)})"
        if expr:
            scope = f"{scope} and ({expr})"
        rows = self.query_rows(
            self._build_filter(tenant_id=tenant_id, expr=scope, include_inactive=False),
            _OUTPUT_FIELDS,
            limit=limit,
        )
        return [
            RetrievedChunk(
                chunk_id=str(row[FIELD_CHUNK_ID]),
                text=str(row.get(FIELD_TEXT, "")),
                score=0.0,
                source=RecallSource.GRAPH,
                metadata=self._row_to_metadata(row),
            )
            for row in rows
        ]

    def drop_collection(self) -> None:
        """删除 collection。"""
        try:
            if self._client.has_collection(self._collection):
                self._client.drop_collection(self._collection)
        except Exception as error:
            raise StorageError(f"删除 collection 失败：{error}") from error

    @staticmethod
    def _build_filter(
        *,
        tenant_id: str | None,
        expr: str | None,
        include_inactive: bool,
    ) -> str:
        """拼装检索过滤表达式。

        默认只返回未软删除的切片；租户条件与调用方表达式用 AND 组合。
        调用方传进来的表达式整体加括号，避免 `a or b` 与默认条件组合后
        优先级被改变（Milvus 的 AND 优先级高于 OR）。
        """
        clauses: list[str] = []
        if not include_inactive:
            clauses.append(f"{FIELD_IS_ACTIVE} == true")
        if tenant_id:
            clauses.append(f"{FIELD_TENANT_ID} == {json.dumps(tenant_id)}")
        if expr:
            clauses.append(f"({expr})")
        return " and ".join(clauses)

    @staticmethod
    def _record_to_row(record: ChunkRecord) -> dict:
        """把领域记录转换成 Milvus 行。

        Args:
            record: 待写入记录。

        Returns:
            可直接 upsert 的字典。
        """
        chunk = record.chunk
        metadata = chunk.metadata
        document = record.document
        created_at = metadata.created_at or datetime.now(UTC)
        return {
            FIELD_CHUNK_ID: metadata.chunk_id,
            FIELD_DOC_ID: metadata.doc_id,
            FIELD_CHUNK_INDEX: metadata.chunk_index,
            FIELD_TEXT: chunk.text,
            FIELD_FILE_NAME: metadata.file_name or document.primary_file_name,
            FIELD_PAGE_NO: metadata.page_no,
            FIELD_PAGE_RANGE: list(metadata.page_range),
            FIELD_HEADING_PATH: metadata.heading_path,
            FIELD_SECTION_TYPE: str(metadata.section_type),
            FIELD_CHAR_COUNT: metadata.char_count,
            FIELD_TOKEN_COUNT: metadata.token_count,
            # Milvus 的 VARCHAR 不接受 None；空字符串表示「无父块」。
            FIELD_PARENT_CHUNK_ID: metadata.parent_chunk_id or "",
            FIELD_CHUNK_LEVEL: str(metadata.chunk_level),
            FIELD_SUMMARY: metadata.summary,
            FIELD_KEYWORDS: list(metadata.keywords),
            FIELD_ENTITY_IDS: list(metadata.entity_ids),
            FIELD_TENANT_ID: metadata.tenant_id,
            FIELD_IS_ACTIVE: metadata.is_active,
            FIELD_CREATED_AT: int(created_at.timestamp() * 1000),
            FIELD_EXTRA: dict(metadata.extra),
            FIELD_FILE_HASH: document.file_hash,
            FIELD_PRODUCT_MODELS: list(document.product_models),
            FIELD_BRAND: document.brand,
            FIELD_PRODUCT_LINE: document.product_line,
            FIELD_CATEGORY: document.category,
            FIELD_DOC_TYPE: document.doc_type,
            FIELD_LANGUAGE: document.language,
            FIELD_DOC_VERSION: document.doc_version,
            FIELD_DENSE_VECTOR: list(record.dense_vector),
            # 阶段 1 不输出稀疏向量，写空字典 —— Milvus 接受空稀疏向量，
            # 这样字段存在但不参与任何检索，与「预留」语义一致。
            FIELD_SPARSE_VECTOR: record.sparse_vector or {},
        }

    @staticmethod
    def _row_to_metadata(row: dict) -> ChunkMetadata:
        """把 Milvus 行还原成切片元数据。

        Args:
            row: 检索或查询返回的行。

        Returns:
            切片元数据。未知的枚举值回退到默认值，避免历史数据让检索崩溃。
        """
        section_type = _safe_enum(
            SectionType, row.get(FIELD_SECTION_TYPE), SectionType.BODY
        )
        chunk_level = _safe_enum(
            ChunkLevel, row.get(FIELD_CHUNK_LEVEL), ChunkLevel.SMALL
        )
        created_ms = row.get(FIELD_CREATED_AT)
        created_at = (
            datetime.fromtimestamp(int(created_ms) / 1000, tz=UTC)
            if created_ms
            else None
        )
        return ChunkMetadata(
            chunk_id=str(row[FIELD_CHUNK_ID]),
            doc_id=str(row[FIELD_DOC_ID]),
            chunk_index=int(row.get(FIELD_CHUNK_INDEX, 0)),
            file_name=str(row.get(FIELD_FILE_NAME, "")),
            page_no=int(row.get(FIELD_PAGE_NO, 1)),
            page_range=tuple(int(value) for value in row.get(FIELD_PAGE_RANGE) or ()),
            heading_path=str(row.get(FIELD_HEADING_PATH, "")),
            section_type=section_type,
            char_count=int(row.get(FIELD_CHAR_COUNT, 0)),
            token_count=int(row.get(FIELD_TOKEN_COUNT, 0)),
            parent_chunk_id=str(row.get(FIELD_PARENT_CHUNK_ID) or "") or None,
            chunk_level=chunk_level,
            summary=str(row.get(FIELD_SUMMARY, "")),
            keywords=tuple(str(value) for value in row.get(FIELD_KEYWORDS) or ()),
            entity_ids=tuple(str(value) for value in row.get(FIELD_ENTITY_IDS) or ()),
            tenant_id=str(row.get(FIELD_TENANT_ID, "default")),
            is_active=bool(row.get(FIELD_IS_ACTIVE, True)),
            created_at=created_at,
            extra={
                **dict(row.get(FIELD_EXTRA) or {}),
                "product_models": json.dumps(
                    row.get(FIELD_PRODUCT_MODELS) or [], ensure_ascii=False
                ),
            },
        )


def _safe_enum[EnumT: Enum](
    enum_type: type[EnumT],
    value: object,
    default: EnumT,
) -> EnumT:
    """把值转成枚举，失败时回退默认值。

    Args:
        enum_type: 枚举类。
        value: 原始值（可能是字符串或 None）。
        default: 无法转换时的默认枚举成员。

    Returns:
        枚举成员。
    """
    try:
        return enum_type(value)  # type: ignore[call-arg]
    except (ValueError, TypeError):
        return default
