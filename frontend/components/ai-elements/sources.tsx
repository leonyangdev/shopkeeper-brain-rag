"use client";

import { BookOpen, FileText, MapPin } from "lucide-react";

import type { Citation } from "@/lib/types";
import { cn } from "@/lib/utils";

/**
 * 引用来源列表 —— 本项目的核心交付物之一。
 *
 * 每条引用都必须是结构化的（文件名 + 页码 + 片段），而不是正文里的
 * `[1]` 纯文本。用户点开就能核对原文，这是 RAG 答案可信度的来源。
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
    <section
      className={cn(
        "rounded-lg border border-border bg-card p-3 shadow-sm",
        className,
      )}
    >
      <header className="mb-2 flex items-center gap-2 text-sm font-medium text-muted-foreground">
        <BookOpen className="size-4" />
        引用来源 · {citations.length} 条
      </header>
      <ol className="space-y-2">
        {citations.map((citation) => (
          <li
            key={`${citation.chunk_id}-${citation.index}`}
            className="rounded-md border border-border/70 bg-background px-3 py-2"
          >
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm">
              <span className="inline-flex size-5 items-center justify-center rounded-full bg-primary text-[11px] font-semibold text-primary-foreground">
                {citation.index}
              </span>
              <FileText className="size-3.5 text-muted-foreground" />
              <span className="font-medium">{citation.file_name}</span>
              {citation.page_no > 0 && (
                <span className="inline-flex items-center gap-1 text-muted-foreground">
                  <MapPin className="size-3.5" />第 {citation.page_no} 页
                </span>
              )}
            </div>
            {citation.heading_path && (
              <p className="mt-1 text-xs text-muted-foreground">
                {citation.heading_path}
              </p>
            )}
            {citation.snippet && (
              <details className="mt-1">
                <summary className="cursor-pointer text-xs text-muted-foreground hover:text-foreground">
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