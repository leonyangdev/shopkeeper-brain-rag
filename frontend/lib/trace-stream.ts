import { API_BASE } from "@/lib/api";
import type { AblationSwitches, AgenticParams, BudgetMode, TraceFrame } from "@/lib/types";

export interface TraceRequest {
  query: string;
  topK: number;
  budgetMode: BudgetMode;
  ablation: AblationSwitches;
  agentic: AgenticParams;
  generate: boolean;
}

/**
 * 读取检索调试的阶段事件流。
 *
 * 为什么手写 SSE 解析而不是用 AI SDK 的 transport：调试页要的是「阶段帧」
 * 而不是聊天消息部件，套 UI Message Stream 协议只会多一层无意义的映射。
 * 也因此不用 EventSource —— 它只支持 GET，带不了问题与开关快照。
 */
export async function streamRetrieveTrace(
  request: TraceRequest,
  onFrame: (frame: TraceFrame) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE}/api/v1/retrieve/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: request.query,
      top_k: request.topK,
      budget_mode: request.budgetMode,
      ablation: request.ablation,
      // 参数与开关一起下发：只传开关的话，重试次数/阈值只能靠改 .env
      // 重启，调试页就无法做参数消融。
      agentic: request.agentic,
      generate: request.generate,
    }),
    signal,
  });

  if (!response.ok || !response.body) {
    // 流开始前的错误仍是普通 HTTP 响应，走统一错误壳取可读消息。
    const payload = (await response.json().catch(() => null)) as {
      message?: string;
    } | null;
    throw new Error(payload?.message ?? `检索调试请求失败（${response.status}）`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    // SSE 以空行分帧；一次 read 可能带来多帧，也可能只有半帧。
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const line = block.split("\n").find((item) => item.startsWith("data: "));
      if (line) {
        const payload = line.slice("data: ".length);
        if (payload !== "[DONE]") onFrame(JSON.parse(payload) as TraceFrame);
      }
      boundary = buffer.indexOf("\n\n");
    }
  }
}
