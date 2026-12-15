/**
 * 后端 API 封装。
 *
 * 设计要点：
 * - 只在这里拼接 base URL 与解析统一响应结构，页面组件不直接写 fetch。
 * - 统一把后端的 `{code, message, trace_id}` 错误转成 `ApiError`，
 *   页面只需展示 `error.message` 与 `error.traceId`。
 * - SSE 不走这里：`useChat` 需要直接拿到原始 Response 做流式解析，
 *   由 `DefaultChatTransport` 指向同一个 base URL。
 */

import type {
  AblationSwitches,
  ApiEnvelope,
  BudgetMode,
  ConversationDetailData,
  ConversationListData,
  CreateConversationData,
  DeleteDocumentData,
  DocumentDetailData,
  DocumentListData,
  HealthData,
  MetricsData,
  ReplaceMessagesData,
  RetrievalQuestion,
  RetrieveData,
  UploadData,
} from "@/lib/types";

// 未显式配置时按页面主机名推导后端地址：从局域网 IP 打开前端时，
// `localhost` 指向的是访问者自己的设备，只有同源主机名才一定可达。
// 部署到独立域名时用 NEXT_PUBLIC_API_BASE_URL 覆盖。
const DEFAULT_API_PORT = "8000";

function isLoopbackHost(hostname: string): boolean {
  return ["localhost", "127.0.0.1", "::1", "[::1]"].includes(hostname);
}

function configuredApiBase(): string | null {
  const configured = process.env.NEXT_PUBLIC_API_BASE_URL?.trim();
  if (!configured) return null;
  const normalized = configured.replace(/\/$/, "");

  // 本机开发常用 .env 写 localhost。手机通过局域网 IP 打开页面时，
  // localhost 指向手机自己，必须忽略这个覆盖值，回退到页面主机名。
  // 真实部署域名不受影响，仍按配置走。
  if (typeof window !== "undefined") {
    try {
      const configuredHost = new URL(normalized).hostname;
      if (
        isLoopbackHost(configuredHost) &&
        !isLoopbackHost(window.location.hostname)
      ) {
        return null;
      }
    } catch {
      // 非绝对 URL 的配置不在这里判断，交给浏览器按原值使用。
    }
  }
  return normalized;
}

function resolveApiBase(): string {
  const configured = configuredApiBase();
  if (configured) return configured;
  if (typeof window !== "undefined") {
    const { protocol, hostname } = window.location;
    return `${protocol}//${hostname}:${DEFAULT_API_PORT}`;
  }
  // 服务端渲染阶段没有 location；该值不会出现在可见文案里，
  // 客户端水合后会按真实主机名重新计算。
  return `http://localhost:${DEFAULT_API_PORT}`;
}

export const API_BASE = resolveApiBase();

export class ApiError extends Error {
  readonly code: string;
  readonly traceId: string;
  readonly status: number;

  constructor(message: string, code: string, traceId: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.traceId = traceId;
    this.status = status;
  }
}

async function parseJson(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
  });
  const payload = (await parseJson(response)) as
    | ApiEnvelope<T>
    | { code?: string; message?: string; trace_id?: string }
    | null;

  if (!response.ok) {
    const errorPayload = payload as {
      code?: string;
      message?: string;
      trace_id?: string;
    } | null;
    throw new ApiError(
      errorPayload?.message ?? `请求失败（HTTP ${response.status}）`,
      errorPayload?.code ?? "HTTP_ERROR",
      errorPayload?.trace_id ?? "",
      response.status,
    );
  }
  return (payload as ApiEnvelope<T>).data;
}

/** 健康检查。该接口不套统一响应壳，直接返回 HealthData。 */
export async function getHealth(): Promise<HealthData> {
  const response = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  if (!response.ok) {
    throw new ApiError(
      `健康检查失败（HTTP ${response.status}）`,
      "HEALTH_CHECK_FAILED",
      "",
      response.status,
    );
  }
  return (await response.json()) as HealthData;
}

export async function listDocuments(options?: {
  page?: number;
  pageSize?: number;
  keyword?: string;
}): Promise<DocumentListData> {
  const params = new URLSearchParams({
    page: String(options?.page ?? 1),
    page_size: String(options?.pageSize ?? 20),
  });
  if (options?.keyword) params.set("keyword", options.keyword);
  return request<DocumentListData>(`/api/v1/documents?${params.toString()}`);
}

export async function getDocument(docId: string): Promise<DocumentDetailData> {
  return request<DocumentDetailData>(
    `/api/v1/documents/${encodeURIComponent(docId)}`,
  );
}

export async function uploadDocument(file: File): Promise<UploadData> {
  const form = new FormData();
  form.append("file", file);
  return request<UploadData>("/api/v1/documents/upload", {
    method: "POST",
    body: form,
  });
}

export async function deleteDocument(
  docId: string,
): Promise<DeleteDocumentData> {
  return request<DeleteDocumentData>(
    `/api/v1/documents/${encodeURIComponent(docId)}`,
    { method: "DELETE" },
  );
}

/**
 * 原始 PDF 的在线阅读地址。
 *
 * 返回 URL 而不是 Blob：浏览器内置的 PDF 阅读器需要直接拿到可被 iframe
 * 加载的地址，走 fetch 会丢掉 Range 请求与内置工具栏。
 */
export function getDocumentFileUrl(docId: string): string {
  return `${API_BASE}/api/v1/documents/${encodeURIComponent(docId)}/file`;
}

/** 只请求题面和筛选字段，离开调试页时可以取消，不触发检索或生成。 */
export async function getRetrievalQuestions(
  signal?: AbortSignal,
): Promise<RetrievalQuestion[]> {
  return request<RetrievalQuestion[]>("/api/v1/retrieve/questions", { signal });
}

export async function retrieve(
  query: string,
  options?: {
    topK?: number;
    budgetMode?: BudgetMode;
    ablation?: AblationSwitches;
  },
): Promise<RetrieveData> {
  return request<RetrieveData>("/api/v1/retrieve", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      top_k: options?.topK ?? 20,
      budget_mode: options?.budgetMode,
      ablation: options?.ablation,
    }),
  });
}

/** 把任意异常转成可展示的文案。 */
export function describeError(error: unknown): string {
  if (error instanceof ApiError) {
    const trace = error.traceId ? `（trace_id: ${error.traceId}）` : "";
    return `${error.message}${trace}`;
  }
  if (error instanceof Error) {
    // 后端没启动、正在重启或端口不通时，浏览器抛出的是英文 TypeError
    // （Chrome: "Failed to fetch"，Safari: "Load failed"）。原样展示会让
    // 使用者以为检索逻辑失败，实际只是连不上服务。
    if (/failed to fetch|load failed|networkerror/i.test(error.message)) {
      return `无法连接后端服务（${API_BASE}），请确认服务已启动后重试`;
    }
    return error.message;
  }
  return "未知错误";
}

export async function listConversations(): Promise<ConversationListData> {
  return request<ConversationListData>("/api/v1/conversations");
}

export async function createConversation(): Promise<CreateConversationData> {
  return request<CreateConversationData>("/api/v1/conversations", {
    method: "POST",
  });
}

export async function getConversation(
  conversationId: string,
): Promise<ConversationDetailData> {
  return request<ConversationDetailData>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}`,
  );
}

/**
 * 整份回写对话消息。
 *
 * 后端语义是「替换」而不是「追加」：前端持有完整消息数组，一轮结束后
 * 整体提交，重试不会产生重复消息。
 */
export async function replaceMessages(
  conversationId: string,
  messages: Array<{
    id: string;
    role: string;
    parts: Array<Record<string, unknown>>;
  }>,
): Promise<ReplaceMessagesData> {
  return request<ReplaceMessagesData>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}/messages`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages }),
    },
  );
}

export async function deleteConversation(
  conversationId: string,
): Promise<{ conversation_id: string; deleted: boolean }> {
  return request<{ conversation_id: string; deleted: boolean }>(
    `/api/v1/conversations/${encodeURIComponent(conversationId)}`,
    { method: "DELETE" },
  );
}

/** 指标看板数据。只读已归档的评测报告，不会触发重新评测。 */
export async function getMetrics(): Promise<MetricsData> {
  return request<MetricsData>("/api/v1/metrics");
}
