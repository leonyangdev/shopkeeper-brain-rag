import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

/** 合并 Tailwind 类名，后出现的类会覆盖冲突的前者。 */
export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** 把毫秒格式化成人类可读的延迟。 */
export function formatDuration(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

/** 截断长文本，用于召回卡片预览。 */
export function truncate(text: string, length = 180): string {
  return text.length > length ? `${text.slice(0, length)}…` : text;
}