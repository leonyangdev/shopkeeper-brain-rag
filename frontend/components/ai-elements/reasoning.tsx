"use client";

import { Brain, ChevronDown } from "lucide-react";
import { useState } from "react";

import { cn } from "@/lib/utils";

/**
 * 检索过程展示。
 *
 * ChatGPT 的推理过程默认折叠，只留一行「已检索知识库」，避免大块卡片
 * 打断阅读。用原生 `<details>` 而不是自研折叠面板：可访问性与键盘交互
 * 由浏览器负责，组件只需要同步展开状态。
 */
export function Reasoning({
  text,
  className,
}: {
  text: string;
  className?: string;
}) {
  const [open, setOpen] = useState(false);

  return (
    <details
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
      className={cn("group", className)}
    >
      <summary className="inline-flex cursor-pointer list-none items-center gap-2 rounded-lg px-1.5 py-1 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground">
        <Brain className="size-3.5" />
        <span>已检索知识库</span>
        <ChevronDown
          className={cn(
            "size-3.5 transition-transform",
            open && "rotate-180",
          )}
        />
      </summary>
      <div className="mt-2 rounded-xl bg-muted/60 px-3 py-2 text-xs leading-6 text-muted-foreground">
        {text}
      </div>
    </details>
  );
}