"""多路召回的构造入口。

职责：注册稠密、稀疏和图谱检索器，为三路注入同一个原文存储。
在分层中的位置：召回能力层工厂。模型、存储和实体链接器由编排层提供。
设计要点：注册顺序也决定了同分时的稳定顺序。API 和评测必须使用同一注册表，
否则同样的候选、权重与开关仍可能产生不同的名次。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.retrieval.base import BaseEntityLinker, BaseRetriever
from shopkeeper_brain.retrieval.dense import DenseRetriever
from shopkeeper_brain.retrieval.graph import GraphRetriever
from shopkeeper_brain.retrieval.sparse import SparseRetriever

if TYPE_CHECKING:
    from shopkeeper_brain.embedding.base import BaseEmbedder
    from shopkeeper_brain.storage.base import BaseVectorStore
    from shopkeeper_brain.storage.graph_base import BaseGraphStore


def build_retrievers(
    settings: Settings,
    *,
    embedder: BaseEmbedder,
    vector_store: BaseVectorStore,
    graph_store: BaseGraphStore,
    entity_linker: BaseEntityLinker,
) -> dict[RecallSource, BaseRetriever]:
    """按固定顺序构造三路检索器，实际执行哪些路由流水线的开关决定。

    Args:
        settings: 图查询跳数、路径上限和原文出处校验预算。
        embedder: 向量查询的编码器。
        vector_store: 共享的原文及向量存储，所有来源返回相同格式的切片 ID。
        graph_store: 负责返回关系及其出处。
        entity_linker: 负责识别查询里的图节点，召回模块无需了解具体算法。

    Returns:
        以召回来源为键的三个检索器，注册时不运行模型或查询数据库。

    Raises:
        无。配置范围在 Settings 初始化时校验。
    """
    return {
        RecallSource.DENSE: DenseRetriever(embedder, vector_store),
        RecallSource.SPARSE: SparseRetriever(embedder, vector_store),
        RecallSource.GRAPH: GraphRetriever(
            graph_store,
            vector_store,
            entity_linker,
            max_hops=settings.graph_max_hops,
            max_paths=settings.graph_top_k,
            source_chunk_limit=(
                settings.graph_source_chunk_limit
                if settings.graph_retrieval_strategy == "provenance"
                else 0
            ),
            min_evidence_chars=settings.graph_min_evidence_chars,
        ),
    }
