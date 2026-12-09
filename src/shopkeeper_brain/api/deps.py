"""API 依赖装配（组合根）与进程级单例。

职责：把能力层的具体实现装配成 `RAGPipeline` / `IndexingPipeline`，
并以惰性单例的方式提供给路由。

在分层中的位置：api/ 的**唯一组合根**，地位等同于 `scripts/` 下的入口。
分层规则要求「api/ 只依赖抽象」，但总得有一个地方决定「用哪个实现」。
本模块就是那个例外：所有具体实现的 import 都收敛在这里，
路由与服务模块只依赖本文件暴露的接口。

设计要点：
- **全部懒加载**：构造 `ApiContainer` 不连接 Milvus、不加载模型、不创建
  线程池。这样 Milvus 暂时不可用时 `/docs` 仍能打开，健康检查也能如实
  报告「未就绪」，而不是让整个应用启动失败。
- **模型实例进程级复用**：BGE-M3 与 Reranker 都是 GB 级模型，每次请求
  新建会反复加载直到 OOM。复用由各能力层工厂的 `lru_cache` 保证。
- **每个请求构造新的 RAGPipeline**：流水线本身只持有组件引用，
  构造成本可以忽略；而 `AblationConfig` 是一次运行的快照，检索调试页
  需要按请求覆盖开关，因此不能把 pipeline 做成全局单例。
"""

from dataclasses import replace

from fastapi import Request

from shopkeeper_brain.api.document_service import DocumentService
from shopkeeper_brain.api.schemas import AblationOverrides, AgenticOverrides
from shopkeeper_brain.chunking.factory import build_chunker
from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.conversation.base import BaseConversationStore
from shopkeeper_brain.conversation.factory import build_conversation_store
from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.agentic import AgenticConfig
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.embedding.base import BaseEmbedder
from shopkeeper_brain.embedding.factory import get_embedder
from shopkeeper_brain.generation.generator import AnswerGenerator
from shopkeeper_brain.generation.litellm_client import LiteLLMClient
from shopkeeper_brain.image_processing.factory import get_image_describer
from shopkeeper_brain.knowledge_graph.augmenter import (
    Neo4jGraphAugmenter,
    NoopGraphAugmenter,
)
from shopkeeper_brain.knowledge_graph.entity_linker import EntityLinker
from shopkeeper_brain.knowledge_graph.factory import get_entity_extractor
from shopkeeper_brain.parsing.base import BaseDocumentParser
from shopkeeper_brain.parsing.factory import build_document_parser
from shopkeeper_brain.pipeline.image_enrichment import ImageEnricher
from shopkeeper_brain.pipeline.indexing import IndexingPipeline
from shopkeeper_brain.pipeline.rag import RAGPipeline
from shopkeeper_brain.query.base import (
    BaseHypotheticalDocumentGenerator,
    BaseQueryRewriter,
)
from shopkeeper_brain.query.factory import (
    build_hypothetical_document_generator,
    build_query_rewriter,
)
from shopkeeper_brain.rerank.base import BaseReranker
from shopkeeper_brain.rerank.factory import get_reranker
from shopkeeper_brain.retrieval.base import BaseRetriever
from shopkeeper_brain.retrieval.dense import DenseRetriever
from shopkeeper_brain.retrieval.factory import build_graph_retriever
from shopkeeper_brain.retrieval.fusion.base import BaseFusion
from shopkeeper_brain.retrieval.fusion.factory import build_fusion
from shopkeeper_brain.retrieval.sparse import SparseRetriever
from shopkeeper_brain.storage.base import BaseVectorStore
from shopkeeper_brain.storage.factory import (
    get_graph_store,
    get_object_store,
    get_vector_store,
)
from shopkeeper_brain.storage.graph_base import BaseGraphStore
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


def resolve_ablation(
    settings: Settings,
    overrides: AblationOverrides | None,
) -> AblationConfig:
    """把服务端配置与请求级覆盖合并成一次运行的开关快照。

    为什么不在请求里直接改 `AblationConfig`：它是 frozen 值对象，
    一次运行必须使用同一份快照，否则报告与日志里记录的开关可能与实际
    执行到一半的配置不一致。

    Args:
        settings: 服务端配置。
        overrides: 请求级覆盖。`None` 或全部为 `None` 时原样使用服务端配置。

    Returns:
        新的不可变开关快照。
    """
    config = settings.to_ablation_config()
    if overrides is None:
        return config
    updates = overrides.updates()
    if not updates:
        return config
    return replace(config, **updates)


def resolve_agentic(
    settings: Settings,
    overrides: AgenticOverrides | None,
) -> AgenticConfig:
    """把服务端配置与请求级覆盖合并成一次运行的自修正参数快照。

    与 `resolve_ablation` 同构：`None` 或全空表示沿用服务端配置，
    显式传入的字段才覆盖。返回值不可变，保证一次运行内参数不漂移。

    Args:
        settings: 服务端配置。
        overrides: 请求级覆盖。

    Returns:
        新的自修正参数快照。

    Raises:
        ConfigError: 覆盖值超出合法范围（由 `AgenticConfig` 校验）。
    """
    config = settings.to_agentic_config()
    if overrides is None:
        return config
    updates = overrides.updates()
    if not updates:
        return config
    return config.with_overrides(updates)


class ApiContainer:
    """API 的组合根与单例容器。"""

    def __init__(self, settings: Settings | None = None) -> None:
        """初始化容器（不连接任何外部服务）。

        Args:
            settings: 配置。省略时使用全局单例。
        """
        self._settings = settings or get_settings()
        # 必须在任何模型库导入之前设置离线变量。
        self._settings.apply_huggingface_env()

        self._store: BaseVectorStore | None = None
        self._embedder: BaseEmbedder | None = None
        self._fusion: BaseFusion | None = None
        self._reranker: BaseReranker | None = None
        self._query_rewriter: BaseQueryRewriter | None = None
        self._hypothetical_document_generator: (
            BaseHypotheticalDocumentGenerator | None
        ) = None
        self._answer_generator: AnswerGenerator | None = None
        self._graph_store: BaseGraphStore | None = None
        self._parser: BaseDocumentParser | None = None
        self._indexing_pipeline: IndexingPipeline | None = None
        self._document_service: DocumentService | None = None
        self._conversation_store: BaseConversationStore | None = None

    @property
    def settings(self) -> Settings:
        """服务端配置。"""
        return self._settings

    @property
    def vector_store(self) -> BaseVectorStore:
        """向量存储单例。首次访问时才连接 Milvus。"""
        if self._store is None:
            self._store = get_vector_store(self._settings)
        return self._store

    @property
    def embedder(self) -> BaseEmbedder:
        """向量化器单例。首次使用时才加载模型。"""
        if self._embedder is None:
            self._embedder = get_embedder(self._settings)
        return self._embedder

    @property
    def fusion(self) -> BaseFusion:
        """融合器实例。无状态，可复用。"""
        if self._fusion is None:
            self._fusion = build_fusion(self._settings)
        return self._fusion

    @property
    def reranker(self) -> BaseReranker:
        """精排器单例。首次使用时才加载模型。"""
        if self._reranker is None:
            self._reranker = get_reranker(self._settings)
        return self._reranker

    @property
    def query_rewriter(self) -> BaseQueryRewriter:
        """查询改写器。"""
        if self._query_rewriter is None:
            self._query_rewriter = build_query_rewriter(self._settings)
        return self._query_rewriter

    @property
    def hypothetical_document_generator(self) -> BaseHypotheticalDocumentGenerator:
        """HyDE 生成器。"""
        if self._hypothetical_document_generator is None:
            self._hypothetical_document_generator = (
                build_hypothetical_document_generator(self._settings)
            )
        return self._hypothetical_document_generator

    @property
    def answer_generator(self) -> AnswerGenerator:
        """答案生成器。LLM 客户端本身很轻，但复用可保持日志中的模型一致。"""
        if self._answer_generator is None:
            llm = LiteLLMClient(
                provider=self._settings.llm_provider,
                model=self._settings.llm_model,
                api_key=self._settings.llm_api_key,
                base_url=self._settings.llm_base_url,
                temperature=self._settings.llm_temperature,
                max_tokens=self._settings.llm_max_tokens,
                timeout_seconds=self._settings.llm_timeout_seconds,
                enable_thinking=self._settings.llm_enable_thinking,
            )
            self._answer_generator = AnswerGenerator(
                llm,
                temperature=self._settings.llm_temperature,
                max_tokens=self._settings.llm_max_tokens,
            )
        return self._answer_generator

    @property
    def graph_store(self) -> BaseGraphStore:
        """图存储单例。未启用图谱时由工厂返回空实现。"""
        if self._graph_store is None:
            self._graph_store = get_graph_store(self._settings)
        return self._graph_store

    @property
    def parser(self) -> BaseDocumentParser:
        """解析器单例。索引流水线与上传去重共用，保证口径一致。"""
        if self._parser is None:
            self._parser = build_document_parser(self._settings)
        return self._parser

    @property
    def indexing_pipeline(self) -> IndexingPipeline:
        """索引流水线单例。"""
        if self._indexing_pipeline is None:
            self._indexing_pipeline = IndexingPipeline(
                parser=self.parser,
                chunker=build_chunker(self._settings),
                embedder=self.embedder,
                store=self.vector_store,
                entity_extractor=get_entity_extractor(self._settings),
                tenant_id=self._settings.default_tenant_id,
                image_enricher=self._build_image_enricher(),
            )
        return self._indexing_pipeline

    @property
    def document_service(self) -> DocumentService:
        """文档管理服务单例。"""
        if self._document_service is None:
            self._document_service = DocumentService(
                settings=self._settings,
                parser=self.parser,
                indexing_pipeline=self.indexing_pipeline,
                store=self.vector_store,
            )
        return self._document_service

    @property
    def conversation_store(self) -> BaseConversationStore:
        """对话记录存储单例。首次访问时才连接 PostgreSQL 并建表。

        惰性构造的意义：Postgres 没起时 `/docs`、问答、检索调试都还能用，
        只有对话记录相关接口报错。
        """
        if self._conversation_store is None:
            self._conversation_store = build_conversation_store(self._settings)
        return self._conversation_store

    def build_rag_pipeline(
        self,
        ablation: AblationConfig | None = None,
        *,
        top_k: int | None = None,
        agentic: AgenticConfig | None = None,
    ) -> RAGPipeline:
        """按开关快照装配一条问答流水线。

        Args:
            ablation: 开关快照。省略时取服务端配置。
            top_k: 每路召回深度。省略时用配置值；检索调试页会按请求覆盖。
            agentic: 自修正参数快照。省略时取服务端配置。

        Returns:
            可直接执行 `retrieve` / `ask` / `stream_answer` 的流水线。
        """
        resolved = ablation or self._settings.to_ablation_config()
        resolved_agentic = agentic or self._settings.to_agentic_config()
        retrievers: dict[RecallSource, BaseRetriever] = {
            RecallSource.DENSE: DenseRetriever(self.embedder, self.vector_store),
            RecallSource.SPARSE: SparseRetriever(self.embedder, self.vector_store),
            RecallSource.GRAPH: build_graph_retriever(
                self._settings, self.graph_store, self.vector_store
            ),
        }
        # 按出处召回时，关系已绑定到实际原文，后置扩图会再次引入无出处的路径。
        augmenter = (
            Neo4jGraphAugmenter(
                self.graph_store,
                EntityLinker(self.graph_store),
                max_hops=self._settings.graph_max_hops,
                max_paths=self._settings.graph_top_k,
            )
            if self._settings.neo4j_enabled
            and resolved.enable_graph_recall
            and self._settings.graph_retrieval_strategy == "confidence"
            else NoopGraphAugmenter()
        )
        # 精排开启时只把少量切片送进 Prompt；关闭时按召回顺序多给一些，
        # 否则正确段落容易被排在第 9、12 位而挡在上下文之外。
        context_top_k = (
            self._settings.rerank_top_k
            if resolved.enable_rerank
            else self._settings.generation_context_top_k
        )
        return RAGPipeline(
            retrievers=retrievers,
            ablation=resolved,
            augmenter=augmenter,
            generator=self.answer_generator,
            fusion=self.fusion,
            reranker=self.reranker,
            query_rewriter=self.query_rewriter,
            hypothetical_document_generator=self.hypothetical_document_generator,
            top_k_by_source={
                RecallSource.DENSE: top_k or self._settings.dense_top_k,
                RecallSource.SPARSE: top_k or self._settings.sparse_top_k,
                RecallSource.GRAPH: self._settings.graph_top_k,
            },
            fusion_top_k=max(self._settings.fusion_top_k, top_k or 0),
            rerank_candidate_top_k=self._settings.rerank_candidate_top_k,
            rerank_output_top_k=max(self._settings.rerank_output_top_k, top_k or 0),
            context_top_k=context_top_k,
            tenant_id=self._settings.default_tenant_id,
            evidence_budget=self._settings.evidence_budget,
            agentic=resolved_agentic,
        )

    def _build_image_enricher(self) -> ImageEnricher | None:
        """按配置构造图片增强器。关闭时返回 None，完全跳过视觉模型。"""
        if not self._settings.image_vision_enabled:
            return None
        describer = get_image_describer(self._settings)
        if describer is None:
            return None
        return ImageEnricher(
            describer,
            get_object_store(self._settings),
            min_width=self._settings.image_min_width,
            min_height=self._settings.image_min_height,
            max_width=self._settings.image_max_width,
            jpeg_quality=self._settings.image_jpeg_quality,
        )

    def close(self) -> None:
        """释放容器持有的资源。应用关闭时调用。"""
        if self._document_service is not None:
            self._document_service.close()
        if self._conversation_store is not None:
            self._conversation_store.close()
        if self._graph_store is not None:
            self._graph_store.close()
        logger.info("API 容器已关闭")


def get_container(request: Request) -> ApiContainer:
    """从应用状态中取出容器。

    通过 `request.app.state` 而不是模块级全局变量，测试可以用
    `app.state.container = FakeContainer()` 替换，不会污染其他用例。
    """
    return request.app.state.container
