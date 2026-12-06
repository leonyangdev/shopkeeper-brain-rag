import { cn } from "@/lib/utils";

/** 通用加载态。用三个呼吸点代替转圈，和 ChatGPT 的思考提示更接近。 */
export function Loader({
  className,
  label = "加载中…",
}: {
  className?: string;
  label?: string;
}) {
  return (
    <div
      className={cn(
        "flex items-center gap-2 text-sm text-muted-foreground",
        className,
      )}
    >
      <span className="flex items-center gap-1">
        <span className="size-1.5 animate-pulse rounded-full bg-current [animation-delay:-0.3s]" />
        <span className="size-1.5 animate-pulse rounded-full bg-current [animation-delay:-0.15s]" />
        <span className="size-1.5 animate-pulse rounded-full bg-current" />
      </span>
      <span>{label}</span>
    </div>
  );
}