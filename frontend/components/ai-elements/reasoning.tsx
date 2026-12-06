"use client";

import { Brain, ChevronDown } from "lucide-react";
import { useState } from "react";

import { cn } from "@/lib/utils";

/**
 * 检索过程展示。
 *
 * 用原生 `<details>` 而不是自研折叠面板：可访问性与键盘交互由浏览器
 * 负责，组件只需要同步展开状态。默认展开，让用户看到「系统检索了什么」，
 * 这正是 RAG 相比纯 LLM 的透明度优势。
 */
export function Reasoning({
  text,
  className,
}: {
  text: string;
  className?: string;
}) {
  const [open, setOpen] = useState(true);

  return (
    <details
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
      className={cn(
        "group rounded-lg border border-border bg-muted/40 text-sm",
        className,
      )}
    >
      <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-muted-foreground">
        <Brain className="size-4" />
        <span className="font-medium">检索过程</span>
        <ChevronDown
          className={cn(
            "ml-auto size-4 transition-transform",
            open && "rotate-180",
          )}
        />
      </summary>
      <div className="border-t border-border px-3 py-2 text-muted-foreground">
        {text}
      </div>
    </details>
  );
}