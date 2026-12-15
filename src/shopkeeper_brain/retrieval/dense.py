"""稠密向量召回。

职责：把问题编码成稠密向量，在 Milvus 中做余弦相似度检索。

在分层中的位置：能力层 retrieval 的具体实现，实现 `BaseRetriever` 契约。

设计要点：
- **只依赖抽象基类**：本模块 import 的是 `embedding/base.py` 与
  `storage/base.py` 的契约，不 import 任何具体实现。具体用 BGE-M3 还是别的
  模型、用 Milvus 还是别的向量库，由编排层注入，因此本类可以单独测试。
- **为什么问题要单独走 `embed_query`**：检索模型常对 query 与 document
  使用不同的指令前缀或池化策略。阶段 2 两者相同，但接口先分开，
  阶段 3 调整时不必回头改调用方。
- **为什么不在本类里做 top_k 截断之外的过滤**：召回只负责「尽量不漏」。
  业务过滤（按型号、租户）通过参数透传给存储层，保持召回逻辑纯粹。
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


class DenseRetriever(BaseRetriever):
    """稠密向量召回。"""

    def __init__(self, embedder: BaseEmbedder, store: BaseVectorStore) -> None:
        """初始化。

        Args:
            embedder: 向量化器。这里只用到 `embed_query`。
            store: 向量存储，提供 `search_dense`。
        """
        self._embedder = embedder
        self._store = store

    @property
    def source(self) -> RecallSource:
        return RecallSource.DENSE

    def retrieve(
        self,
        query: str,
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        scope: ProductScope | None = None,
    ) -> list[RetrievedChunk]:
        """用稠密向量检索候选切片。

        Args:
            query: 用户问题。空白问题直接返回空列表 —— 空字符串编码出的
                向量会与所有切片产生无意义的相似度，浪费一次检索。
            top_k: 返回数量上限。
            tenant_id: 租户过滤。
            scope: 用户明确指定的型号范围。缺省时沿用全库检索。
            expr: 额外标量过滤表达式。

        Returns:
            按余弦相似度降序的候选切片。

        Raises:
            RetrievalError: 向量化或存储检索失败。
        """
        if not query.strip() or top_k <= 0:
            return []

        try:
            batch = self._embedder.embed_query(query, with_sparse=False)
            if not batch.dense_vectors:
                raise RetrievalError("查询向量化结果为空")
            chunks = self._store.search_dense(
                batch.dense_vectors[0],
                top_k,
                tenant_id=tenant_id,
                expr=scope.combine(expr) if scope else expr,
            )
        except ShopkeeperBrainError as error:
            # 统一成 RetrievalError：调用方只需处理一种「召回失败」，
            # 具体是模型加载失败还是 Milvus 超时，由日志里的 cause 呈现。
            raise RetrievalError(f"稠密召回失败：{error}") from error

        logger.debug(
            "稠密召回完成",
            query_length=len(query),
            top_k=top_k,
            hits=len(chunks),
        )
        return chunks
