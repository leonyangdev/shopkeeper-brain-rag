"use client";

import { BookOpen, FileText, MapPin } from "lucide-react";

import type { Citation } from "@/lib/types";
import { cn } from "@/lib/utils";

/**
 * 引用来源列表 —— 本项目的核心交付物之一。
 *
 * 每条引用都必须是结构化的（文件名 + 页码 + 片段），而不是正文里的
 * `[1]` 纯文本。视觉上做成轻量列表而不是大边框卡片，避免抢走正文注意力。
 */
export function Sources({
  citations,
  className,
}: {
  citations: Citation[];
  className?: string;
}) {
  if (citations.length === 0) return null;

  return (
    <section className={cn("space-y-2", className)}>
      <header className="flex items-center gap-2 px-1.5 text-xs font-medium text-muted-foreground">
        <BookOpen className="size-3.5" />
        引用来源 · {citations.length} 条
      </header>
      <ol className="space-y-1.5">
        {citations.map((citation) => (
          <li
            key={`${citation.chunk_id}-${citation.index}`}
            className="rounded-xl border border-border bg-card px-3.5 py-2.5"
          >
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm">
              <span className="inline-flex size-5 shrink-0 items-center justify-center rounded-full bg-muted text-[11px] font-semibold text-foreground">
                {citation.index}
              </span>
              <FileText className="size-3.5 shrink-0 text-muted-foreground" />
              <span className="min-w-0 truncate font-medium">
                {citation.file_name}
              </span>
              {citation.page_no > 0 && (
                <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
                  <MapPin className="size-3.5" />第 {citation.page_no} 页
                </span>
              )}
            </div>
            {citation.heading_path && (
              <p className="mt-1 pl-7 text-xs text-muted-foreground">
                {citation.heading_path}
              </p>
            )}
            {citation.snippet && (
              <details className="mt-1 pl-7">
                <summary className="cursor-pointer text-xs text-muted-foreground transition-colors hover:text-foreground">
                  查看原文片段
                </summary>
                <blockquote className="mt-1 border-l-2 border-border pl-3 text-xs leading-6 text-muted-foreground">
                  {citation.snippet}
                </blockquote>
              </details>
            )}
          </li>
        ))}
      </ol>
    </section>
  );
}