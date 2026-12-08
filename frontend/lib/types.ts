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

export interface RetrieveData extends RetrievalTrace {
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

export interface MetricsData {
  generated_at: string;
  eval_set: string;
  questions: number;
  focus_key: string;
  steps: MetricStep[];
  generation: GenerationStats[];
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
  enable_self_correction: boolean;
}

/** 开关的中文名，调试页与说明文档共用。 */
export const ABLATION_LABELS: Record<keyof AblationSwitches, string> = {
  enable_query_rewrite: "查询改写",
  enable_hypothetical_document: "HyDE 假设文档",
  enable_dense_recall: "稠密召回",
  enable_sparse_recall: "稀疏召回",
  enable_graph_recall: "图谱召回（阶段 5）",
  enable_fusion: "RRF 融合",
  enable_rerank: "BGE 精排",
  enable_self_correction: "自修正（阶段 6）",
};

export const DEFAULT_ABLATION: AblationSwitches = {
  enable_query_rewrite: false,
  enable_hypothetical_document: false,
  enable_dense_recall: true,
  enable_sparse_recall: true,
  enable_graph_recall: true,
  enable_fusion: true,
  enable_rerank: true,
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
export type StageName = "query" | "recall" | "fusion" | "rerank" | "context" | "graph";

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
  chunks: RetrievedChunk[];
}

export interface ContextStagePayload {
  chunks: RetrievedChunk[];
}

export interface GraphStagePayload {
  paths: string[];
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
 * 检索调试流式接口的帧。
 *
 * 手写联合类型而不是 `any`：帧的 `type` 与 `stage` 是画布点亮的唯一依据，
 * 后端改字段时 `npm run typecheck` 会直接报错，而不是等画布不亮才发现。
 */
export type TraceFrame =
  | {
      type: "start";
      trace_id: string;
      ablation: AblationSwitches;
      config_fingerprint: string;
    }
  | { type: "stage"; stage: "query"; elapsed_ms: number; payload: QueryStagePayload }
  | {
      type: "stage";
      stage: "recall";
      elapsed_ms: number;
      payload: RecallStagePayload;
    }
  | {
      type: "stage";
      stage: "fusion";
      elapsed_ms: number;
      payload: FusionStagePayload;
    }
  | {
      type: "stage";
      stage: "rerank";
      elapsed_ms: number;
      payload: RerankStagePayload;
    }
  | {
      type: "stage";
      stage: "context";
      elapsed_ms: number;
      payload: ContextStagePayload;
    }
  | { type: "stage"; stage: "graph"; elapsed_ms: number; payload: GraphStagePayload }
  | { type: "answer-delta"; text: string }
  | ({ type: "answer" } & AnswerPayload)
  | {
      type: "done";
      trace_id: string;
      question: string;
      retrieval_query: string;
      ranked_chunk_ids: string[];
      context_count: number;
      elapsed_ms: number;
    }
  | { type: "error"; message: string };