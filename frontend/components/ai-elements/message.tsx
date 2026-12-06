import { Bot, User } from "lucide-react";

import { cn } from "@/lib/utils";

/** 单条消息容器。用户消息右对齐，助手消息左对齐并占满内容宽度。 */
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

  return (
    <article
      className={cn(
        "flex w-full gap-3",
        isUser ? "flex-row-reverse" : "flex-row",
        className,
      )}
    >
      <div
        className={cn(
          "mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-full border",
          isUser
            ? "border-primary bg-primary text-primary-foreground"
            : "border-border bg-muted text-muted-foreground",
        )}
      >
        {isUser ? <User className="size-4" /> : <Bot className="size-4" />}
      </div>
      <div
        className={cn(
          "min-w-0 flex-1",
          isUser ? "flex flex-col items-end" : "flex flex-col items-stretch",
        )}
      >
        {children}
      </div>
    </article>
  );
}

/** 消息正文容器。用户消息使用气泡样式，助手消息保持通透便于阅读长文。 */
export function MessageContent({
  children,
  isUser = false,
  className,
}: {
  children: React.ReactNode;
  isUser?: boolean;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "w-full",
        isUser
          ? "max-w-[85%] rounded-2xl rounded-tr-sm bg-primary px-4 py-2.5 text-sm leading-6 text-primary-foreground"
          : "space-y-3",
        className,
      )}
    >
      {children}
    </div>
  );
}