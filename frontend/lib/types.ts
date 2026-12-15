/**
 * 与后端契约对应的 TypeScript 类型。
 *
 * 这里刻意手写而不是从 OpenAPI 自动生成：阶段 4 的接口数量很少，
 * 手写类型能顺便当作「前端到底依赖哪些字段」的清单；若后端改了字段，
 * `npm run typecheck` 会直接报错。
 */

export interface ApiEnvelope<T> {
  code: string;
  message: string;
  data: T;
  trace_id: string;
}

export interface ErrorPayload {
  code: string;
  message: string;
  trace_id: string;
}

export interface HealthComponent {
  status: string;
  detail: string;
}

export interface HealthData {
  status: string;
  components: Record<string, HealthComponent>;
  config_fingerprint: string;
  ablation: AblationSwitches;
  /** 自修正参数的默认快照；旧后端可能不返回，按可选处理。 */
  agentic?: Partial<AgenticParams>;
  trace_id: string;
}

export interface Citation {
  index: number;
  chunk_id: string;
  file_name: string;
  page_no: number;
  heading_path: string;
  snippet: string;
}

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  text: string;
  score: number;
  source: string;
  rank: number;
  file_name: string;
  page_no: number;
  heading_path: string;
  section_type: string;
  char_count: number;
  entity_ids: string[];
  graph_paths: string[];
}

export interface RetrievalTrace {
  trace_id: string;
  question: string;
  retrieval_query: string;
  recall: Record<string, RetrievedChunk[]>;
  ranked_chunk_ids: string[];
  contexts: RetrievedChunk[];
  context_count: number;
  graph_paths: string[];
}

/** 指纹不包含深度。回看名次时需要本次执行的各阶段候选上限。 */
export interface RetrievalBudget {
  dense_top_k: number;
  sparse_top_k: number;
  graph_top_k: number;
  fusion_top_k: number;
  rerank_candidate_top_k: number;
  rerank_output_top_k: number;
  context_top_k: number;
}

export type BudgetMode = "uniform" | "evaluation";

/** 题库只用来填写问题。题型和划分不属于检索请求，不能成为模型提示。 */
export interface RetrievalQuestion {
  id: string;
  question: string;
  dimension: string;
  split: string;
}

export interface RetrieveData extends RetrievalTrace {
  retrieval_budget?: RetrievalBudget;
  ablation: AblationSwitches;
  config_fingerprint: string;
  elapsed_ms: number;
}

export type DocumentStatus =
  | "active"
  | "indexing"
  | "queued"
  | "failed"
  | "inactive";

export interface DocumentItem {
  doc_id: string;
  file_names: string[];
  product_models: string[];
  brand: string;
  doc_type: string;
  status: DocumentStatus;
  chunk_count: number;
  job_id: string | null;
  message: string;
}

export interface DocumentListData {
  items: DocumentItem[];
  total: number;
  page: number;
  page_size: number;
}

export interface DocumentDetailData {
  item: DocumentItem;
}

export interface UploadData {
  doc_id: string;
  job_id: string;
  file_names: string[];
  status: string;
  message: string;
}

export interface DeleteDocumentData {
  doc_id: string;
  deleted_chunks: number;
}

/** 对话列表项。不含消息正文，只用于侧边栏。 */
export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ConversationListData {
  items: ConversationSummary[];
}

/**
 * 服务端返回的一条消息。
 *
 * `parts` 保持后端原样，不在这里声明成 AI SDK 的联合类型：它跨网络传输，
 * 只能是宽松结构；真正使用时再断言为 `UIMessage`，避免把协议细节复制两遍。
 */
export interface ConversationMessage {
  id: string;
  role: string;
  parts: Array<Record<string, unknown>>;
}

export interface ConversationDetailData {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: ConversationMessage[];
}

export interface CreateConversationData {
  conversation_id: string;
}

export interface ReplaceMessagesData {
  conversation_id: string;
  title: string;
  message_count: number;
}

/** ── 指标看板 ── */

export interface LatencyStats {
  mean: number;
  p50: number;
  p95: number;
  max: number;
}

export interface DimensionMetrics {
  evaluated: number;
  recall_1?: number;
  recall_5?: number;
  mrr_at_10?: number;
  hit_rate_5?: number;
  complete_evidence_5?: number | null;
}

export interface PipelineSnapshot {
  parser: string;
  chunk_strategy: string;
  chunk_size: number;
  chunk_overlap: number;
  embedding: string;
  reranker: string;
  rrf_k: number | string;
  top_k: number;
}

export interface MetricStep {
  key: string;
  label: string;
  group: "version" | "ablation";
  config: string;
  notes: string;
  rebaseline: boolean;
  focus: boolean;
  questions: number;
  skipped_no_gold: number;
  eval_set: string;
  generated_at: string;
  config_fingerprint: string;
  recall: Record<"1" | "3" | "5", number>;
  mrr_at_10: number;
  hit_rate_5: number;
  complete_evidence_5?: number | null;
  latency: LatencyStats;
  /** 自修正的代价；阶段 6 之前的报告没有这一节，后端会回 0。 */
  self_correction: {
    mean_llm_calls: number;
    mean_attempts: number;
    refused_rate: number;
  };
  by_dimension: Record<string, DimensionMetrics>;
  ablation: Record<string, boolean>;
  /** 自修正参数快照；旧报告没有这一节。 */
  agentic?: Record<string, number>;
  pipeline: PipelineSnapshot;
  annotation_gaps: Array<Record<string, unknown>>;
}

export interface GenerationStats {
  key: string;
  label: string;
  total: number;
  answered: number;
  refused: number;
  refusal_rate: number;
  avg_latency_ms: number;
  avg_citations: number;
  judgements: Record<string, number>;
  reviewed: boolean;
}

export interface RoadmapItem {
  key: string;
  label: string;
  stage: string;
  status: string;
  switch: string;
  note: string;
}

export interface RagasMetricStats {
  /** 均值，已由后端换算成 0~100。 */
  mean: number;
  scored: number;
  skipped: number;
}

/** 一轮 RAGAS 生成质量评测。 */
export interface RagasRun {
  key: string;
  tag: string;
  split: string;
  /** 本轮相对上一轮改了什么，调优对比的核心字段。 */
  change: string;
  generated_at: string;
  questions: number;
  answered: number;
  refused: number;
  errors: number;
  metrics: Record<string, RagasMetricStats>;
  by_dimension: Record<string, Record<string, RagasMetricStats>>;
  refusal: {
    rate: number;
    out_of_scope_rate: number;
    out_of_scope_questions: number;
  };
  latency_p95_ms: number;
  judge_model: string;
  config_fingerprint: string;
  context_top_k: number;
  system_prompt_sha1: string;
}

export interface MetricsData {
  generated_at: string;
  eval_set: string;
  questions: number;
  focus_key: string;
  steps: MetricStep[];
  generation: GenerationStats[];
  /** 阶段 7 的 RAGAS 逐轮结果；没有跑过时为空数组。 */
  ragas: RagasRun[];
  roadmap: RoadmapItem[];
}

export interface AblationSwitches {
  enable_query_rewrite: boolean;
  enable_hypothetical_document: boolean;
  enable_dense_recall: boolean;
  enable_sparse_recall: boolean;
  enable_graph_recall: boolean;
  enable_fusion: boolean;
  enable_rerank: boolean;
  enable_product_scope: boolean;
  enable_graph_coverage: boolean;
  enable_contextual_reranking: boolean;
  enable_hop_aware_reranking: boolean;
  enable_evidence_completion: boolean;
  enable_graph_score_fusion: boolean;
  enable_dynamic_top_k: boolean;
  enable_iterative_retrieval: boolean;
  enable_self_correction: boolean;
}

/** 开关的中文名，调试页与说明文档共用。 */
export const ABLATION_LABELS: Record<keyof AblationSwitches, string> = {
  enable_query_rewrite: "查询改写",
  enable_hypothetical_document: "HyDE 假设文档",
  enable_dense_recall: "稠密召回",
  enable_sparse_recall: "稀疏召回",
  enable_graph_recall: "图谱召回",
  enable_fusion: "RRF 融合",
  enable_rerank: "BGE 精排",
  enable_product_scope: "限定适用手册",
  enable_graph_coverage: "图谱证据覆盖",
  enable_contextual_reranking: "精排补充型号与章节",
  enable_hop_aware_reranking: "按跳精排",
  enable_evidence_completion: "证据链补全",
  enable_graph_score_fusion: "图分融合",
  enable_dynamic_top_k: "动态 Top K",
  enable_iterative_retrieval: "迭代检索",
  enable_self_correction: "自修正",
};

/**
 * 自修正参数。
 *
 * 这些值不是开关而是「强度」：同样开启自修正，重试 1 次与 3 次的成本、
 * 延迟和指标都不一样。调试页必须能直接调它们，否则做不了参数消融。
 */
export interface AgenticParams {
  max_retry: number;
  context_quality_threshold: number;
  context_quality_min_strength: number;
  context_quality_min_coverage: number;
  grounding_min_overlap: number;
  history_turns: number;
}

/** 参数的中文名与输入约束，调试页与说明共用。 */
export const AGENTIC_FIELDS: Array<{
  key: keyof AgenticParams;
  label: string;
  step: number;
  min: number;
  max: number;
  hint: string;
}> = [
  {
    key: "max_retry",
    label: "最大重试次数",
    step: 1,
    min: 0,
    max: 5,
    hint: "0 表示首轮不合格直接拒答",
  },
  {
    key: "context_quality_threshold",
    label: "质量综合分阈值",
    step: 0.01,
    min: 0,
    max: 1,
    hint: "低于它触发重试",
  },
  {
    key: "context_quality_min_strength",
    label: "精排首条下限",
    step: 0.01,
    min: 0,
    max: 1,
    hint: "首条证据过弱也算不达标",
  },
  {
    key: "context_quality_min_coverage",
    label: "词项覆盖率下限",
    step: 0.01,
    min: 0,
    max: 1,
    hint: "型号/术语一点没出现就重试",
  },
  {
    key: "grounding_min_overlap",
    label: "答案落地重合度",
    step: 0.01,
    min: 0,
    max: 1,
    hint: "低于它只记告警，不重答",
  },
  {
    key: "history_turns",
    label: "记忆保留轮数",
    step: 1,
    min: 0,
    max: 10,
    hint: "多轮对话保留最近几轮",
  },
];

export const DEFAULT_AGENTIC: AgenticParams = {
  max_retry: 2,
  context_quality_threshold: 0.6,
  context_quality_min_strength: 0.35,
  context_quality_min_coverage: 0.3,
  grounding_min_overlap: 0.3,
  history_turns: 3,
};

export const DEFAULT_ABLATION: AblationSwitches = {
  enable_query_rewrite: false,
  enable_hypothetical_document: false,
  enable_dense_recall: true,
  enable_sparse_recall: true,
  enable_graph_recall: true,
  enable_fusion: true,
  enable_rerank: true,
  enable_product_scope: true,
  enable_graph_coverage: true,
  enable_contextual_reranking: true,
  enable_hop_aware_reranking: true,
  enable_evidence_completion: true,
  enable_graph_score_fusion: false,
  enable_dynamic_top_k: false,
  enable_iterative_retrieval: false,
  enable_self_correction: false,
};

/** 聊天数据部件。AI SDK 会把它们放进 message.parts。 */
export type ChatPart =
  | { type: "text"; text: string }
  | { type: "reasoning"; text: string }
  | {
      type: "data-citations";
      data: {
        citations: Citation[];
        status: string;
        is_refused: boolean;
        trace_id: string;
      };
    }
  | {
      type: "data-answer";
      data: {
        text: string;
        status: string;
        is_refused: boolean;
        refused_reason: string;
        trace_id: string;
        citations: Citation[];
      };
    }
  | { type: "data-retrieval-trace"; data: RetrievalTrace };

/** 检索调试的阶段名。与后端 SSE 帧的 `stage` 字段一一对应。 */
export type StageName =
  | "query"
  | "recall"
  | "fusion"
  | "rerank"
  | "context"
  | "graph"
  | "evaluate";

export interface QueryStagePayload {
  question: string;
  retrieval_query: string;
  applied_rewrite: boolean;
  applied_hyde: boolean;
}

export interface RecallStagePayload {
  source: string;
  chunks: RetrievedChunk[];
}

export interface FusionStagePayload {
  method: "single" | "rrf" | "interleave";
  chunks: RetrievedChunk[];
}

export interface RerankStagePayload {
  applied: boolean;
  candidates: number;
  /** 补全后的实际输入顺序和整题打分顺序。旧服务没有这两个字段。 */
  input_chunk_ids?: string[];
  semantic_chunk_ids?: string[] | null;
  chunks: RetrievedChunk[];
}

export interface ContextStagePayload {
  chunks: RetrievedChunk[];
}

export interface GraphStagePayload {
  paths: string[];
}

/** 上下文质量闸门的判定结果。只在本轮走了自修正图时出现。 */
export interface EvaluateStagePayload {
  score: number;
  passed: boolean;
  reasons: string[];
}

export interface AnswerPayload {
  text: string;
  status: string;
  is_refused: boolean;
  refused_reason: string;
  trace_id: string;
  citations: Citation[];
}

/**
 * 阶段帧。
 *
 * `attempt` 是第几轮查询（从 1 开始）。自修正开启时同一条链路会重复推送，
 * 画布据此判断「是新的一轮，需要重置后再点亮」。
 */
export type StageFrame =
  | { stage: "query"; elapsed_ms: number; attempt: number; payload: QueryStagePayload }
  | { stage: "recall"; elapsed_ms: number; attempt: number; payload: RecallStagePayload }
  | { stage: "fusion"; elapsed_ms: number; attempt: number; payload: FusionStagePayload }
  | { stage: "rerank"; elapsed_ms: number; attempt: number; payload: RerankStagePayload }
  | {
      stage: "context";
      elapsed_ms: number;
      attempt: number;
      payload: ContextStagePayload;
    }
  | { stage: "graph"; elapsed_ms: number; attempt: number; payload: GraphStagePayload }
  | {
      stage: "evaluate";
      elapsed_ms: number;
      attempt: number;
      payload: EvaluateStagePayload;
    };

export type TraceFrame =
  | {
      type: "start";
      trace_id: string;
      retrieval_budget?: RetrievalBudget;
      ablation: AblationSwitches;
      agentic?: Partial<AgenticParams>;
      config_fingerprint: string;
    }
  | ({ type: "stage" } & StageFrame)
  | { type: "answer-delta"; text: string }
  | ({ type: "answer" } & AnswerPayload)
  | {
      type: "done";
      trace_id: string;
      question: string;
      retrieval_query: string;
      ranked_chunk_ids: string[];
      context_count: number;
      /** 本次实际跑了多少轮检索；直线路径恒为 1。 */
      attempts?: number;
      quality_score?: number;
      refused?: boolean;
      elapsed_ms: number;
    }
  | { type: "error"; message: string };
