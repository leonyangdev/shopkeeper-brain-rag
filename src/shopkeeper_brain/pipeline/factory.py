"""检索生成流水线的公共装配入口。

职责：把各入口提供的模型和存储接到同一套召回、排序与证据预算上。
在分层中的位置：编排层，通过工厂构造能力，通过抽象契约注入依赖。
设计要点：脚本按进程、服务按请求构造流水线。重对象的生命周期留给调用方，
但不能让五个入口各写一套型号目录、图谱策略或候选截断规则。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.agentic import AgenticConfig
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.embedding.base import BaseEmbedder
from shopkeeper_brain.knowledge_graph.augmenter import GraphAugmenter
from shopkeeper_brain.knowledge_graph.factory import build_entity_linker
from shopkeeper_brain.pipeline.budget import RetrievalBudget
from shopkeeper_brain.pipeline.rag import RAGPipeline
from shopkeeper_brain.query.base import (
    BaseHypotheticalDocumentGenerator,
    BaseQueryRewriter,
)
from shopkeeper_brain.rerank.base import BaseReranker
from shopkeeper_brain.retrieval.factory import build_retrievers
from shopkeeper_brain.retrieval.fusion.base import BaseFusion
from shopkeeper_brain.storage.base import BaseVectorStore
from shopkeeper_brain.storage.graph_base import BaseGraphStore

if TYPE_CHECKING:
    from shopkeeper_brain.generation.generator import AnswerGenerator


def build_rag_pipeline(
    settings: Settings,
    *,
    ablation: AblationConfig,
    embedder: BaseEmbedder,
    vector_store: BaseVectorStore,
    graph_store: BaseGraphStore,
    augmenter: GraphAugmenter,
    fusion: BaseFusion,
    reranker: BaseReranker,
    query_rewriter: BaseQueryRewriter,
    hypothetical_document_generator: BaseHypotheticalDocumentGenerator,
    generator: AnswerGenerator | None = None,
    agentic: AgenticConfig | None = None,
    budget: RetrievalBudget | None = None,
) -> RAGPipeline:
    """使用同一原文库解析型号、召回切片并核实图路径，防止各入口的索引错配。

    Args:
        settings: 候选预算、租户、图策略等非消融配置。
        ablation: 本轮已经合并请求覆盖值的开关快照。
        embedder: 稠密和稀疏召回共用的编码器。
        vector_store: 提供手册目录、向量和原文的存储。
        graph_store: 提供实体目录和路径的图存储。
        augmenter: 生成前的图谱增强器，使用原文出处策略时可传空实现。
        fusion: 多路融合器。
        reranker: 整题和子问题共用的精排器。
        query_rewriter: 查询改写器。
        hypothetical_document_generator: 假设文档生成器。
        generator: 答案生成器，检索评测可省略。
        agentic: 请求级自修正参数，省略时使用配置值。
        budget: 各阶段共享的候选与上下文上限。省略时沿用常规问答配置。

    Returns:
        本次请求独立的流水线，模型和底层连接仍由外部复用。

    Raises:
        无。具体开关组合在执行检索前统一校验。
    """
    sources = build_retrievers(
        settings,
        embedder=embedder,
        vector_store=vector_store,
        graph_store=graph_store,
        entity_linker=build_entity_linker(
            graph_store,
            expand_families=settings.graph_retrieval_strategy == "provenance",
        ),
    )
    budget = budget or RetrievalBudget.for_query(settings, ablation)
    return RAGPipeline(
        retrievers=sources,
        product_catalog=vector_store,
        ablation=ablation,
        augmenter=augmenter,
        generator=generator,
        fusion=fusion,
        reranker=reranker,
        query_rewriter=query_rewriter,
        hypothetical_document_generator=hypothetical_document_generator,
        top_k_by_source={
            RecallSource.DENSE: budget.dense_top_k,
            RecallSource.SPARSE: budget.sparse_top_k,
            RecallSource.GRAPH: budget.graph_top_k,
        },
        fusion_top_k=budget.fusion_top_k,
        rerank_candidate_top_k=budget.rerank_candidate_top_k,
        rerank_output_top_k=budget.rerank_output_top_k,
        context_top_k=budget.context_top_k,
        tenant_id=settings.default_tenant_id,
        evidence_budget=settings.evidence_budget,
        agentic=agentic or settings.to_agentic_config(),
    )
