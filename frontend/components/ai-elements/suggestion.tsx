import { Sparkles } from "lucide-react";

import { cn } from "@/lib/utils";

/** 常见问题推荐。点击后直接作为问题发送。 */
export function Suggestion({
  suggestions,
  onPick,
  className,
}: {
  suggestions: string[];
  onPick: (value: string) => void;
  className?: string;
}) {
  return (
    <div className={cn("flex flex-wrap gap-2", className)}>
      {suggestions.map((suggestion) => (
        <button
          key={suggestion}
          type="button"
          onClick={() => onPick(suggestion)}
          className="inline-flex items-center gap-1.5 rounded-full border border-border bg-card px-3 py-1.5 text-left text-xs text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
        >
          <Sparkles className="size-3.5" />
          {suggestion}
        </button>
      ))}
    </div>
  );
}