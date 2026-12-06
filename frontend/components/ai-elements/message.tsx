import { Sparkles } from "lucide-react";

import { cn } from "@/lib/utils";

/**
 * 单条消息容器。
 *
 * 用户消息右对齐、浅灰气泡、不显示头像 —— 与 ChatGPT 一致，头像只留给
 * 助手，避免每条消息都出现两个圆形图标造成视觉噪音。
 */
export function Message({
  role,
  children,
  className,
}: {
  role: string;
  children: React.ReactNode;
  className?: string;
}) {
  const isUser = role === "user";

  if (isUser) {
    return (
      <article className={cn("flex w-full justify-end", className)}>
        <div className="max-w-[85%] rounded-3xl bg-muted px-4 py-2.5 text-[15px] leading-7 sm:px-5">
          {children}
        </div>
      </article>
    );
  }

  return (
    <article className={cn("flex w-full gap-3", className)}>
      <div className="mt-1 flex size-7 shrink-0 items-center justify-center rounded-full bg-foreground text-background">
        <Sparkles className="size-3.5" />
      </div>
      <div className="min-w-0 flex-1 space-y-3">{children}</div>
    </article>
  );
}

/** 消息正文容器。气泡与头像由 Message 负责，这里只保证宽度可收缩。 */
export function MessageContent({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return <div className={cn("w-full min-w-0", className)}>{children}</div>;
}