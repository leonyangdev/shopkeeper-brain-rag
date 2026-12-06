"use client";

import { useChat } from "@ai-sdk/react";
import { DefaultChatTransport } from "ai";
import { AlertCircle } from "lucide-react";
import { useMemo, useState } from "react";

import { Conversation } from "@/components/ai-elements/conversation";
import { Loader } from "@/components/ai-elements/loader";
import { Message, MessageContent } from "@/components/ai-elements/message";
import { PromptInput } from "@/components/ai-elements/prompt-input";
import { Reasoning } from "@/components/ai-elements/reasoning";
import { Response } from "@/components/ai-elements/response";
import { Sources } from "@/components/ai-elements/sources";
import { Suggestion } from "@/components/ai-elements/suggestion";
import { API_BASE } from "@/lib/api";
import type { ChatPart } from "@/lib/types";

const SUGGESTIONS = [
  "华为擎云 W515X 如何安装内存？",
  "H3C LA2608 网关默认管理地址是什么？",
  "UT196 万用表如何测量直流电压？",
  "华为显示器 B3-241H 有哪些接口？",
];

export default function ChatPage() {
  const [input, setInput] = useState("");
  const transport = useMemo(
    () => new DefaultChatTransport({ api: `${API_BASE}/api/v1/chat` }),
    [],
  );
  const { messages, sendMessage, status, stop, error } = useChat({ transport });

  const busy = status === "streaming" || status === "submitted";
  const lastMessageId = messages[messages.length - 1]?.id;

  const submit = (text: string) => {
    const question = text.trim();
    if (!question || busy) return;
    sendMessage({ text: question });
    setInput("");
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {messages.length === 0 ? (
        <EmptyState onPick={submit} />
      ) : (
        <Conversation>
          {messages.map((message) => (
            <Message key={message.id} role={message.role}>
              <MessageParts
                role={message.role}
                parts={message.parts as unknown as ChatPart[]}
                streaming={status === "streaming" && message.id === lastMessageId}
              />
            </Message>
          ))}
          {status === "submitted" && (
            <div className="pl-11">
              <Loader label="正在检索知识库…" />
            </div>
          )}
        </Conversation>
      )}

      {error && (
        <div className="mx-auto mb-2 flex w-full max-w-3xl items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-4 py-2 text-sm text-rose-700">
          <AlertCircle className="size-4 shrink-0" />
          {error.message}
        </div>
      )}

      <div className="shrink-0 border-t border-border bg-background/80 backdrop-blur">
        <div className="mx-auto w-full max-w-3xl px-4 py-3">
          <PromptInput
            value={input}
            onChange={setInput}
            onSubmit={() => submit(input)}
            onStop={stop}
            status={status}
            disabled={status === "submitted"}
          />
        </div>
      </div>
    </div>
  );
}

function EmptyState({ onPick }: { onPick: (value: string) => void }) {
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center px-4">
      <div className="w-full max-w-2xl space-y-6 py-12">
        <div className="space-y-2 text-center">
          <h1 className="text-2xl font-semibold tracking-tight">
            设备售后知识库
          </h1>
          <p className="text-sm text-muted-foreground">
            基于说明书原文回答，每个结论都附带文件名与页码。资料不足时会明确拒答。
          </p>
        </div>
        <Suggestion
          suggestions={SUGGESTIONS}
          onPick={onPick}
          className="justify-center"
        />
      </div>
    </div>
  );
}

function MessageParts({
  role,
  parts,
  streaming,
}: {
  role: string;
  parts: ChatPart[];
  streaming: boolean;
}) {
  const isUser = role === "user";
  const answer = parts.find(
    (part): part is Extract<ChatPart, { type: "data-answer" }> =>
      part.type === "data-answer",
  );
  const citations = parts.find(
    (part): part is Extract<ChatPart, { type: "data-citations" }> =>
      part.type === "data-citations",
  );
  const refused = answer?.data.is_refused ?? false;

  return (
    <MessageContent isUser={isUser}>
      {parts.map((part, index) => {
        if (part.type === "reasoning") {
          return <Reasoning key={`reasoning-${index}`} text={part.text} />;
        }
        if (part.type === "text") {
          // 一旦服务端判定拒答，之前流出的半截答案不再展示：
          // 用 data-answer 里的完整拒答文案统一替换，避免「半段答案 + 拒答提示」并存。
          if (refused) return null;
          return (
            <Response
              key={`text-${index}`}
              streaming={streaming && !refused}
            >
              {part.text}
            </Response>
          );
        }
        if (part.type === "data-citations" && part.data.citations.length > 0) {
          return (
            <Sources
              key={`citations-${index}`}
              citations={part.data.citations}
            />
          );
        }
        return null;
      })}
      {refused && answer && <Response>{answer.data.text}</Response>}
      {refused && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
          <AlertCircle className="mt-0.5 size-4 shrink-0" />
          <span>
            已拒答：{answer?.data.refused_reason || "现有资料不足以回答"}
          </span>
        </div>
      )}
      {citations && citations.data.citations.length === 0 && !refused && (
        <p className="text-xs text-muted-foreground">本次答案没有可回溯的引用。</p>
      )}
    </MessageContent>
  );
}