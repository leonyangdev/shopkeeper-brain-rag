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
  DeleteDocumentData,
  DocumentDetailData,
  DocumentListData,
  HealthData,
  RetrieveData,
  UploadData,
} from "@/lib/types";

export const API_BASE = (
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/$/, "");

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

export async function retrieve(
  query: string,
  options?: {
    topK?: number;
    ablation?: AblationSwitches;
  },
): Promise<RetrieveData> {
  return request<RetrieveData>("/api/v1/retrieve", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      top_k: options?.topK ?? 20,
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
  if (error instanceof Error) return error.message;
  return "未知错误";
}