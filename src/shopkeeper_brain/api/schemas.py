"""API 请求与响应模型。

职责：定义 Swagger 上可见的契约。所有字段都带中文说明，示例值直接写进
`Field`，让 `/docs` 不依赖外部文档就能看懂怎么调。

在分层中的位置：api/ 的协议层。只依赖 `core/` 的枚举与值对象，不依赖
任何能力层实现。

设计要点：
- **请求模型宽松、响应模型严格**：请求允许多余字段（AI SDK 会附带
  `id`、`trigger` 等我们不需要的键），响应则逐字段声明，避免把内部
  结构变化无意暴露给前端。
- **消融开关用 `None` 表示「不覆盖」**：`false` 与「未传」语义不同。
  若用默认 False，前端没勾选的开关会意外把服务端配置关掉。
"""

from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):  # noqa: UP046 - Pydantic v2 对 PEP 695 泛型的支持随版本变化，先用稳定写法
    """统一成功响应。

    Args:
        code: 固定为 `OK`，前端据此判断成功。
        message: 人类可读说明。
        data: 业务数据。
        trace_id: 请求追踪 ID，日志与前端共用。
    """

    code: str = "OK"
    message: str = "success"
    data: T
    trace_id: str = ""


class ErrorResponse(BaseModel):
    """统一错误响应。"""

    code: str = Field(examples=["DUPLICATE_DOCUMENT"])
    message: str = Field(examples=["该文档已存在，请勿重复上传"])
    trace_id: str = Field(examples=["a1b2c3d4"])


class AblationOverrides(BaseModel):
    """消融开关覆盖。

    所有字段默认 `None` 表示「沿用服务端配置」。传 `False` 才表示显式关闭。
    """

    enable_query_rewrite: bool | None = None
    enable_hypothetical_document: bool | None = None
    enable_dense_recall: bool | None = None
    enable_sparse_recall: bool | None = None
    enable_graph_recall: bool | None = None
    enable_fusion: bool | None = None
    enable_rerank: bool | None = None
    enable_self_correction: bool | None = None
    enable_hop_aware_reranking: bool | None = None
    enable_graph_score_fusion: bool | None = None
    enable_dynamic_top_k: bool | None = None
    enable_iterative_retrieval: bool | None = None
    enable_evidence_completion: bool | None = None
    enable_graph_coverage: bool | None = Field(
        default=None, description="在固定上下文预算内优先覆盖不同的图谱证据。"
    )
    enable_product_scope: bool | None = Field(
        default=None, description="原问题命中型号目录时，仅在适用手册中检索。"
    )
    enable_contextual_reranking: bool | None = Field(
        default=None, description="补充精排输入的型号和章节信息，引用保留切片原文。"
    )

    def updates(self) -> dict[str, bool]:
        """只返回被显式设置的开关。"""
        return {
            key: value for key, value in self.model_dump().items() if value is not None
        }


class AgenticOverrides(BaseModel):
    """自修正参数覆盖。

    与 `AblationOverrides` 一样，字段默认 `None` 表示「沿用服务端配置」。
    这些是数值而不是布尔开关，因此单独建模：混进消融开关会让开关快照的
    类型变脏，前端也没法直接渲染成 Switch。
    """

    max_retry: int | None = Field(default=None, ge=0)
    context_quality_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    context_quality_min_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    context_quality_min_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    grounding_min_overlap: float | None = Field(default=None, ge=0.0, le=1.0)
    history_turns: int | None = Field(default=None, ge=0)

    def updates(self) -> dict[str, int | float]:
        """只返回被显式设置的参数。"""
        return {
            key: value for key, value in self.model_dump().items() if value is not None
        }


class HealthComponent(BaseModel):
    """单个依赖组件的健康状态。"""

    status: str = Field(examples=["ok"])
    detail: str = Field(default="", examples=["2592 个切片"])


class HealthData(BaseModel):
    """健康检查结果。

    整体 `status` 为 `ok` 或 `degraded`。后者表示服务能启动但某个依赖
    不可用，例如 Milvus 连接失败时文档管理与检索都不可用。
    """

    status: str = Field(examples=["ok"])
    components: dict[str, HealthComponent]
    # 当前服务端开关快照。调试页用它初始化开关，而不是在前端硬编码默认值 ——
    # 否则 `.env` 改了开关，调试页显示的仍是旧状态。
    ablation: dict[str, bool] = Field(default_factory=dict)
    # 自修正参数的默认快照，与开关一起给调试页做初始值。
    agentic: dict[str, float] = Field(default_factory=dict)
    config_fingerprint: str = ""
    trace_id: str = ""


class DocumentItem(BaseModel):
    """文档列表项。"""

    doc_id: str
    file_names: list[str] = Field(default_factory=list)
    product_models: list[str] = Field(default_factory=list)
    brand: str = ""
    doc_type: str = ""
    status: str = Field(
        default="active",
        examples=["active"],
        description="active / indexing / queued / failed",
    )
    chunk_count: int = 0
    job_id: str | None = None
    message: str = ""


class DocumentListData(BaseModel):
    """分页文档列表。"""

    items: list[DocumentItem]
    total: int
    page: int
    page_size: int


class DocumentDetailData(BaseModel):
    """文档详情。"""

    item: DocumentItem


class UploadData(BaseModel):
    """上传响应。

    上传是异步索引：接口先返回 `job_id`，前端轮询文档详情直到状态变为
    `active` 或 `failed`。之所以不阻塞到索引完成，是因为 MinerU + OCR
    可能需要数分钟，HTTP 连接等不起。
    """

    doc_id: str
    job_id: str
    file_names: list[str]
    status: str = Field(examples=["queued"])
    message: str = "已加入索引队列"


class DeleteDocumentData(BaseModel):
    """删除结果。"""

    doc_id: str
    deleted_chunks: int


class ConversationItem(BaseModel):
    """对话列表项。不含消息正文，避免列表接口把整段历史都拖下来。"""

    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int


class ConversationListData(BaseModel):
    """对话列表。"""

    items: list[ConversationItem]


class ConversationMessage(BaseModel):
    """一条消息。

    `id` 沿用前端生成的消息 ID，`parts` 是 AI SDK 的部件数组原样返回 ——
    前端可以直接塞回 `useChat` 的 `messages`，不需要再做一次协议转换。
    """

    id: str
    role: str
    parts: list[dict[str, Any]]


class ConversationDetailData(BaseModel):
    """对话详情。"""

    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[ConversationMessage]


class CreateConversationData(BaseModel):
    """新建对话的返回。"""

    conversation_id: str


class ReplaceMessagesRequest(BaseModel):
    """整份替换对话消息。

    前端持有完整消息数组，一轮结束后整体回写；后端不需要知道「哪条是新增」。
    """

    messages: list[ConversationMessage] = Field(max_length=500)


class ReplaceMessagesData(BaseModel):
    """保存结果。"""

    conversation_id: str
    title: str
    message_count: int


class LatencyStats(BaseModel):
    """检索延迟分位。单位毫秒。"""

    mean: float
    p50: float
    p95: float
    max: float


class DimensionMetrics(BaseModel):
    """单个维度的检索指标。百分比字段已换算为 0~100。"""

    evaluated: int
    recall_1: float | None = None
    recall_5: float | None = None
    mrr_at_10: float | None = None
    hit_rate_5: float | None = None
    # 前 5 条上下文是否覆盖全部黄金切片。旧报告没有该指标时为 None。
    complete_evidence_5: float | None = None


class PipelineSnapshot(BaseModel):
    """非消融的流水线配置。与消融开关分开，才能解释「换了切片策略」这类差异。"""

    parser: str
    chunk_strategy: str
    chunk_size: int
    chunk_overlap: int
    embedding: str
    reranker: str
    rrf_k: int | str
    top_k: int


class SelfCorrectionStats(BaseModel):
    """自修正的代价。阶段 6 之前的报告没有这一节，字段全部给默认值。"""

    mean_llm_calls: float = 0.0
    mean_attempts: float = 0.0
    refused_rate: float = 0.0


class MetricStep(BaseModel):
    """时间轴上的一个版本或消融步骤。"""

    key: str
    label: str
    group: str
    config: str
    notes: str
    # 口径变化（而非技术增益）的步骤为 True，前端会在图上断开或标注。
    rebaseline: bool
    focus: bool
    questions: int
    skipped_no_gold: int
    eval_set: str
    generated_at: str
    config_fingerprint: str
    recall: dict[str, float]
    mrr_at_10: float
    hit_rate_5: float
    complete_evidence_5: float | None = None
    latency: LatencyStats
    self_correction: SelfCorrectionStats = SelfCorrectionStats()
    by_dimension: dict[str, DimensionMetrics]
    ablation: dict[str, bool]
    # 自修正参数快照。旧报告没有这一节，默认空字典，前端据此隐藏。
    agentic: dict[str, float] = Field(default_factory=dict)
    pipeline: PipelineSnapshot
    annotation_gaps: list[dict[str, Any]]


class GenerationStats(BaseModel):
    """生成评测的回答行为统计。

    `reviewed` 为 False 表示该版本尚未人工判定，`judgements` 里只有
    「待复核」，此时不能计算正确率。
    """

    key: str
    label: str
    total: int
    answered: int
    refused: int
    refusal_rate: float
    avg_latency_ms: float
    avg_citations: float
    judgements: dict[str, int]
    reviewed: bool


class RoadmapItem(BaseModel):
    """后续阶段占位。未评测，因此没有指标字段。"""

    key: str
    label: str
    stage: str
    status: str
    switch: str
    note: str


class RagasMetricStats(BaseModel):
    """RAGAS 单指标汇总。

    `scored` 与 `skipped` 必须一起暴露：均值只对有效题取平均，
    如果只看均值，会误以为所有题都参与了评分。
    """

    mean: float
    scored: int
    skipped: int


class RagasRefusalStats(BaseModel):
    """生成侧拒答统计。`out_of_scope` 单独给出，避免被整体均值稀释。"""

    rate: float
    out_of_scope_rate: float = 0.0
    out_of_scope_questions: int = 0


class RagasRun(BaseModel):
    """一轮 RAGAS 评测。

    这里不把逐题明细放进看板响应：80 题 × 上下文原文会让接口膨胀到几百 KB，
    而看板只需要趋势与配置。明细保留在 `data/eval/reports/phase7/*.json`，
    需要复盘时直接打开报告。
    """

    key: str
    tag: str
    split: str
    change: str
    generated_at: str
    questions: int
    answered: int
    refused: int
    errors: int
    # 指标名 → 统计。均值已换算成 0~100，与检索指标口径一致。
    metrics: dict[str, RagasMetricStats]
    by_dimension: dict[str, dict[str, RagasMetricStats]]
    refusal: RagasRefusalStats
    latency_p95_ms: float
    judge_model: str
    config_fingerprint: str
    context_top_k: int
    system_prompt_sha1: str


class MetricsData(BaseModel):
    """指标看板的完整数据。"""

    generated_at: str
    eval_set: str
    questions: int
    focus_key: str
    steps: list[MetricStep]
    generation: list[GenerationStats]
    ragas: list[RagasRun] = Field(default_factory=list)
    roadmap: list[RoadmapItem]


class ChatMessageIn(BaseModel):
    """AI SDK 的 UIMessage 精简结构。

    兼容两种输入：
    - `parts`：AI SDK 7 的默认格式，文本在 `{"type": "text", "text": ...}`；
    - `content`：普通聊天接口常见的纯字符串格式，便于 curl 调试。
    """

    role: str = "user"
    content: str | None = None
    parts: list[dict[str, Any]] | None = None


class ChatRequest(BaseModel):
    """问答请求。"""

    messages: list[ChatMessageIn] = Field(default_factory=list)
    question: str | None = Field(
        default=None,
        description="兼容 curl 的简化字段；与 messages 同时存在时优先使用它",
    )
    ablation: AblationOverrides | None = None
    agentic: AgenticOverrides | None = None
    thread_id: str | None = Field(
        default=None,
        description=(
            "会话 ID。启用自修正时用于多轮记忆（Checkpointer 按它隔离历史）；"
            "省略或为空表示单轮问答，不读写任何历史。"
        ),
    )


class CitationData(BaseModel):
    """结构化引用。"""

    index: int
    chunk_id: str
    file_name: str
    page_no: int = 1
    heading_path: str = ""
    snippet: str = ""


class RetrievedChunkData(BaseModel):
    """一条召回结果。"""

    chunk_id: str
    doc_id: str
    text: str
    score: float
    source: str
    rank: int
    file_name: str = ""
    page_no: int = 1
    heading_path: str = ""
    section_type: str = "body"
    char_count: int = 0
    entity_ids: list[str] = Field(default_factory=list)
    graph_paths: list[str] = Field(default_factory=list)


class RetrievalQuestion(BaseModel):
    """调试页可供选择的题面，严格限制向浏览器公开的字段。

    题型和划分只帮助人选题。检索仍只接收可编辑的问题正文，避免标准答案、
    黄金文档和切片 ID 进入提示词或影响检索范围。
    """

    id: str
    question: str
    dimension: str
    split: str


class RetrieveRequest(BaseModel):
    """检索调试请求。"""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=20, ge=1, le=100)
    budget_mode: Literal["uniform", "evaluation"] = Field(
        default="uniform",
        description=(
            "uniform 统一覆盖各路深度。evaluation 与检索评测共用预算，"
            "只用 top_k 覆盖稠密路和榜单深度，稀疏和图谱沿用服务配置。"
        ),
    )
    ablation: AblationOverrides | None = None
    agentic: AgenticOverrides | None = None


class RetrieveStreamRequest(RetrieveRequest):
    """检索调试（流式阶段事件）请求。

    `generate` 决定是否在检索之后继续调用生成模型。调试页默认打开它以画出
    完整的链路。关闭后跳过答案生成，查询改写、HyDE 和自修正仍可能调用 LLM。
    """

    generate: bool = True


class RetrieveData(BaseModel):
    """检索全过程。

    保留分路结果而不是只给合并后的列表，调试页才能回答「这条来自哪一路、
    排名多少、为什么被精排提到前面」。
    """

    trace_id: str
    question: str
    retrieval_query: str
    ablation: dict[str, bool]
    agentic: dict[str, float] = Field(default_factory=dict)
    config_fingerprint: str
    retrieval_budget: dict[str, int]
    elapsed_ms: float
    recall: dict[str, list[RetrievedChunkData]]
    ranked_chunk_ids: list[str]
    contexts: list[RetrievedChunkData]
    context_count: int
    graph_paths: list[str] = Field(default_factory=list)
