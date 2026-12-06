"use client";

import { ArrowUp, Square } from "lucide-react";
import { useEffect, useRef, type KeyboardEvent } from "react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

/**
 * 输入框。
 *
 * 外观向 ChatGPT 的 composer 靠拢：大圆角、轻边框、右下角圆形发送按钮。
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
  placeholder = "询问设备售后知识库…",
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
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // 输入多行时让输入框随内容长高，但封顶 160px，避免遮住整段对话。
  // 高度只能由内容实时决定，无法用 Tailwind 的静态类表达。
  useEffect(() => {
    const element = textareaRef.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 160)}px`;
  }, [value]);

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      if (!busy && value.trim()) onSubmit();
    }
  };

  return (
    <div
      className={cn(
        "relative rounded-[26px] border border-black/10 bg-card shadow-[0_2px_12px_rgba(0,0,0,0.04)] transition-shadow focus-within:border-black/15 focus-within:shadow-[0_4px_20px_rgba(0,0,0,0.07)]",
        className,
      )}
    >
      <Textarea
        ref={textareaRef}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={handleKeyDown}
        rows={1}
        disabled={disabled}
        placeholder={placeholder}
        className="max-h-40 min-h-[52px] resize-none border-0 bg-transparent py-3.5 pl-4 pr-14 text-[15px] leading-6 shadow-none focus-visible:border-0 focus-visible:ring-0"
      />
      <div className="absolute bottom-2.5 right-2.5">
        {busy ? (
          <Button
            variant="outline"
            size="icon"
            aria-label="停止生成"
            onClick={onStop}
            className="size-8 rounded-full bg-background"
          >
            <Square className="size-3 fill-current" />
          </Button>
        ) : (
          <Button
            size="icon"
            aria-label="发送"
            onClick={onSubmit}
            disabled={disabled || !value.trim()}
            className="size-8 rounded-full disabled:bg-black/10 disabled:text-black/30"
          >
            <ArrowUp className="size-4" />
          </Button>
        )}
      </div>
    </div>
  );
}