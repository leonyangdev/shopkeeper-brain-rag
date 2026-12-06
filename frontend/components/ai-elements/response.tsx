import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { cn } from "@/lib/utils";

/**
 * Markdown 渲染。
 *
 * `streaming=true` 时在末尾显示闪烁光标。Markdown 在半个表格或半个
 * 代码块时也能渲染，react-markdown 不会抛错，这正适合流式场景。
 */
export function Response({
  children,
  className,
  streaming = false,
}: {
  children: string;
  className?: string;
  streaming?: boolean;
}) {
  return (
    <div
      className={cn(
        "prose prose-neutral max-w-none break-words text-[15.5px] leading-7",
        "prose-headings:scroll-mt-20 prose-headings:font-semibold",
        "prose-p:my-2 prose-ul:my-2 prose-ol:my-2 prose-li:my-0.5",
        "prose-code:rounded prose-code:bg-muted prose-code:px-1 prose-code:py-0.5 prose-code:text-[0.9em]",
        "prose-pre:bg-zinc-900 prose-pre:text-zinc-50",
        "prose-table:text-sm",
        streaming && "streaming-caret",
        className,
      )}
    >
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{children}</ReactMarkdown>
    </div>
  );
}