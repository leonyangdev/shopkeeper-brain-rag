import { cn } from "@/lib/utils";

/**
 * 开关。
 *
 * 用原生 button + role="switch" 而不是 checkbox：视觉上能做成 ChatGPT
 * 设置项里的滑动开关，同时保留键盘空格切换与 aria-checked 语义。
 */
export function Switch({
  checked,
  disabled = false,
  onCheckedChange,
  label,
  className,
}: {
  checked: boolean;
  disabled?: boolean;
  onCheckedChange: (checked: boolean) => void;
  label: string;
  className?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onCheckedChange(!checked)}
      className={cn(
        "relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors outline-none focus-visible:ring-2 focus-visible:ring-foreground/20",
        checked ? "bg-foreground" : "bg-black/15",
        disabled && "cursor-not-allowed opacity-40",
        className,
      )}
    >
      <span
        className={cn(
          "size-4 rounded-full bg-white shadow-sm transition-transform",
          checked ? "translate-x-[18px]" : "translate-x-0.5",
        )}
      />
    </button>
  );
}