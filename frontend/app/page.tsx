"use client";

import { useChat } from "@ai-sdk/react";
import { DefaultChatTransport } from "ai";
import { AlertCircle, Sparkles } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { Conversation } from "@/components/ai-elements/conversation";
import { Loader } from "@/components/ai-elements/loader";
import { Message, MessageContent } from "@/components/ai-elements/message";
import { PromptInput } from "@/components/ai-elements/prompt-input";
import { Reasoning } from "@/components/ai-elements/reasoning";
import { Response } from "@/components/ai-elements/response";
import { Sources } from "@/components/ai-elements/sources";
import {
  Suggestion,
  type SuggestionItem,
} from "@/components/ai-elements/suggestion";
import { API_BASE } from "@/lib/api";
import { NEW_CHAT_EVENT } from "@/lib/events";
import type { ChatPart } from "@/lib/types";

const SUGGESTIONS: SuggestionItem[] = [
  {
    title: "硬件安装",
    prompt: "华为擎云 W515X 如何安装内存？",
  },
  {
    title: "网络配置",
    prompt: "H3C LA2608 网关默认管理地址是什么？",
  },
  {
    title: "仪器使用",
    prompt: "UT196 万用表如何测量直流电压？",
  },
  {
    title: "接口规格",
    prompt: "华为显示器 B3-241H 有哪些接口？",
  },
];

export default function ChatPage() {
  const [input, setInput] = useState("");
  const transport = useMemo(
    () => new DefaultChatTransport({ api: `${API_BASE}/api/v1/chat` }),
    [],
  );
  const { messages, sendMessage, status, stop, error, setMessages } = useChat({
    transport,
  });

  // 侧边栏的「新对话」通过自定义事件清空消息，避免为这一处交互引入全局状态。
  useEffect(() => {
    const reset = () => setMessages([]);
    window.addEventListener(NEW_CHAT_EVENT, reset);
    return () => window.removeEventListener(NEW_CHAT_EVENT, reset);
  }, [setMessages]);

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
      <header className="hidden h-14 shrink-0 items-center justify-between px-6 lg:flex">
        <span className="text-sm font-medium text-foreground/80">
          设备售后知识库
        </span>
        <span className="rounded-full border border-border px-2.5 py-1 text-[11px] text-muted-foreground">
          BGE-M3 · DeepSeek
        </span>
      </header>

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
            <div className="flex items-center gap-3 pl-10">
              <Loader label="正在检索知识库…" />
            </div>
          )}
        </Conversation>
      )}

      {error && (
        <div className="mx-auto w-full max-w-3xl px-4 sm:px-6">
          <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
            <AlertCircle className="size-4 shrink-0" />
            {error.message}
          </div>
        </div>
      )}

      <div className="shrink-0 bg-gradient-to-t from-background via-background to-transparent px-4 pb-3 pt-2 sm:px-6">
        <div className="mx-auto w-full max-w-3xl">
          <PromptInput
            value={input}
            onChange={setInput}
            onSubmit={() => submit(input)}
            onStop={stop}
            status={status}
            disabled={status === "submitted"}
          />
          <p className="mt-2 text-center text-[11px] leading-5 text-muted-foreground">
            掌柜智库可能会出错，请核对引用原文。
          </p>
        </div>
      </div>
    </div>
  );
}

function EmptyState({ onPick }: { onPick: (value: string) => void }) {
  return (
    <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto">
      <div className="flex min-h-full items-center justify-center px-4 py-6">
        <div className="w-full max-w-2xl space-y-6">
          <div className="space-y-3 text-center">
            <div className="mx-auto flex size-12 items-center justify-center rounded-2xl bg-foreground text-background [@media(max-height:700px)]:hidden">
              <Sparkles className="size-6" />
            </div>
            <h1 className="text-2xl font-semibold tracking-tight">
              有什么可以帮你的？
            </h1>
            <p className="mx-auto max-w-md text-sm leading-6 text-muted-foreground">
              基于设备说明书原文回答，每个结论都附带文件名与页码。资料不足时会明确拒答。
            </p>
          </div>
          <Suggestion suggestions={SUGGESTIONS} onPick={onPick} />
        </div>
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
    <MessageContent>
      {parts.map((part, index) => {
        if (part.type === "reasoning") {
          return <Reasoning key={`reasoning-${index}`} text={part.text} />;
        }
        if (part.type === "text") {
          // 用户消息按纯文本渲染，避免 Markdown 在气泡里产生多余段落间距。
          if (isUser) {
            return (
              <p
                key={`text-${index}`}
                className="whitespace-pre-wrap break-words"
              >
                {part.text}
              </p>
            );
          }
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
        <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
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