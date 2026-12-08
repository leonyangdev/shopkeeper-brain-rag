"""图谱召回装配。

职责：为服务和评测提供相同的图谱候选策略及预算。
在分层中的位置：召回能力的组合入口。
设计要点：出处策略与多跳排序开关分开配置，便于固定同一批候选做排序消融。
"""

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.knowledge_graph.entity_linker import EntityLinker
from shopkeeper_brain.retrieval.base import BaseRetriever
from shopkeeper_brain.retrieval.graph import GraphRetriever
from shopkeeper_brain.storage.base import BaseVectorStore
from shopkeeper_brain.storage.graph_base import BaseGraphStore


def build_graph_retriever(
    settings: Settings,
    graph_store: BaseGraphStore,
    vector_store: BaseVectorStore,
) -> BaseRetriever:
    """组装图谱召回器，分别注入图路径与原文检索接口。"""
    use_provenance = settings.graph_retrieval_strategy == "provenance"
    return GraphRetriever(
        graph_store,
        vector_store,
        EntityLinker(graph_store, expand_families=use_provenance),
        max_hops=settings.graph_max_hops,
        max_paths=settings.graph_top_k,
        source_chunk_limit=settings.graph_source_chunk_limit if use_provenance else 0,
        min_evidence_chars=settings.graph_min_evidence_chars,
    )
