import { ArrowUpRight } from "lucide-react";

import { cn } from "@/lib/utils";

export interface SuggestionItem {
  title: string;
  prompt: string;
}

/** 常见问题推荐。用「短标题 + 具体问题」的卡片，点击后直接发送。 */
export function Suggestion({
  suggestions,
  onPick,
  className,
}: {
  suggestions: SuggestionItem[];
  onPick: (value: string) => void;
  className?: string;
}) {
  return (
    <div className={cn("grid gap-2 sm:grid-cols-2", className)}>
      {suggestions.map((suggestion) => (
        <button
          key={suggestion.prompt}
          type="button"
          onClick={() => onPick(suggestion.prompt)}
          className="group flex min-h-20 flex-col justify-between rounded-2xl border border-border bg-card p-4 text-left transition-colors hover:bg-muted/60"
        >
          <span className="flex items-start justify-between gap-2">
            <span className="text-sm font-medium">{suggestion.title}</span>
            <ArrowUpRight className="size-4 shrink-0 text-muted-foreground transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5" />
          </span>
          <span className="mt-2 line-clamp-2 text-xs leading-5 text-muted-foreground">
            {suggestion.prompt}
          </span>
        </button>
      ))}
    </div>
  );
}