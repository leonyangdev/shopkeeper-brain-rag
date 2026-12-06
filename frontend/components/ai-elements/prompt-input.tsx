"use client";

import { Send, Square } from "lucide-react";
import type { KeyboardEvent } from "react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

/**
 * 输入框。
 *
 * Enter 发送、Shift+Enter 换行是聊天界面的既定习惯；流式进行中把发送
 * 按钮换成停止，让用户可以中断长回答（对应 `useChat` 的 `stop`）。
 */
export function PromptInput({
  value,
  onChange,
  onSubmit,
  onStop,
  status,
  disabled = false,
  placeholder = "输入问题，Enter 发送，Shift+Enter 换行",
  className,
}: {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onStop?: () => void;
  status: string;
  disabled?: boolean;
  placeholder?: string;
  className?: string;
}) {
  const busy = status === "streaming" || status === "submitted";

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      if (!busy && value.trim()) onSubmit();
    }
  };

  return (
    <div
      className={cn(
        "rounded-xl border border-border bg-card p-2 shadow-sm focus-within:ring-2 focus-within:ring-ring",
        className,
      )}
    >
      <Textarea
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={handleKeyDown}
        rows={2}
        disabled={disabled}
        placeholder={placeholder}
        className="min-h-14 border-0 bg-transparent p-2 shadow-none focus-visible:ring-0"
      />
      <div className="flex items-center justify-between px-1 pb-0.5">
        <span className="text-xs text-muted-foreground">
          {busy ? "正在生成，可点击停止" : "答案严格依据知识库，并附带引用"}
        </span>
        {busy ? (
          <Button variant="outline" size="sm" onClick={onStop}>
            <Square className="size-3.5" />
            停止
          </Button>
        ) : (
          <Button
            size="sm"
            onClick={onSubmit}
            disabled={disabled || !value.trim()}
          >
            <Send className="size-3.5" />
            发送
          </Button>
        )}
      </div>
    </div>
  );
}