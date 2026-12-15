"""稀疏向量召回。

职责：把问题编码成 BGE-M3 的稀疏 lexical weight，在 Milvus 中做内积检索。

在分层中的位置：能力层 retrieval 的具体实现，实现 `BaseRetriever` 契约。

设计要点：
- **为什么稀疏召回对 `exact_code` 维度关键**：稠密向量把「UT196」这类型号
  压缩进一个 1024 维语义向量，型号之间的字面差异容易被语义相似性抹平；
  稀疏向量保留 token 级权重，型号、故障码、专有名词会得到精确匹配分。
  这正是阶段 2.1 中 `exact_code` 从 45.83% 退化到 33.33% 后最需要的补丁。
- **为什么查询要单独请求稀疏输出**：BGE-M3 一次前向可以同时产出稠密与稀疏，
  但索引时只写入稠密（阶段 1）会浪费一次前向。这里显式
  `with_sparse=True`，避免调用方误以为拿到的批次里一定有稀疏向量。
- **为什么空稀疏向量直接返回空列表**：空字典在 Milvus 中没有有效词项，
  强行检索只会得到无意义结果。召回层提前拦截，编排层无需特判。
"""

from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.product_scope import ProductScope
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.embedding.base import BaseEmbedder
from shopkeeper_brain.exceptions import RetrievalError, ShopkeeperBrainError
from shopkeeper_brain.retrieval.base import BaseRetriever
from shopkeeper_brain.storage.base import BaseVectorStore
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class SparseRetriever(BaseRetriever):
    """稀疏向量召回。"""

    def __init__(self, embedder: BaseEmbedder, store: BaseVectorStore) -> None:
        """初始化。

        Args:
            embedder: 向量化器。这里只用到 `embed_query(..., with_sparse=True)`。
            store: 向量存储，提供 `search_sparse`。
        """
        self._embedder = embedder
        self._store = store

    @property
    def source(self) -> RecallSource:
        return RecallSource.SPARSE

    def retrieve(
        self,
        query: str,
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        scope: ProductScope | None = None,
    ) -> list[RetrievedChunk]:
        """用稀疏向量检索候选切片。

        Args:
            query: 用户问题。空白问题直接返回空列表。
            top_k: 返回数量上限。
            tenant_id: 租户过滤。
            scope: 用户明确指定的型号范围。缺省时沿用全库检索。
            expr: 额外标量过滤表达式。

        Returns:
            按内积降序的候选切片。

        Raises:
            RetrievalError: 向量化或存储检索失败。
        """
        if not query.strip() or top_k <= 0:
            return []

        try:
            batch = self._embedder.embed_query(query, with_sparse=True)
            if not batch.sparse_vectors:
                raise RetrievalError("查询稀疏向量化结果为空")
            sparse_vector = batch.sparse_vectors[0]
            if not sparse_vector:
                # 查询全由停用词/标点组成时 BGE-M3 可能给不出有效词项。
                # 这不是错误，而是「这一路没有可用信号」。
                logger.debug(
                    "查询没有有效稀疏词项，跳过稀疏召回", query_length=len(query)
                )
                return []
            chunks = self._store.search_sparse(
                sparse_vector,
                top_k,
                tenant_id=tenant_id,
                expr=scope.combine(expr) if scope else expr,
            )
        except ShopkeeperBrainError as error:
            # 与稠密召回一致：统一成 RetrievalError，调用方只处理一种失败。
            raise RetrievalError(f"稀疏召回失败：{error}") from error

        logger.debug(
            "稀疏召回完成",
            query_length=len(query),
            top_k=top_k,
            sparse_terms=len(sparse_vector),
            hits=len(chunks),
        )
        return chunks
