"use client";

import { useEffect, useRef } from "react";

import { cn } from "@/lib/utils";

/**
 * 对话容器。
 *
 * 自动滚动只在用户本来就接近底部时触发。若用户向上翻看引用，新的
 * token 不应该把他拽回底部 —— 这是聊天界面最常见的体验问题之一。
 */
export function Conversation({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const pinnedToBottom = useRef(true);

  const handleScroll = () => {
    const element = containerRef.current;
    if (!element) return;
    const distance =
      element.scrollHeight - element.scrollTop - element.clientHeight;
    pinnedToBottom.current = distance < 120;
  };

  useEffect(() => {
    if (pinnedToBottom.current) {
      endRef.current?.scrollIntoView({ block: "end" });
    }
  }, [children]);

  return (
    <div
      ref={containerRef}
      onScroll={handleScroll}
      className={cn(
        "scrollbar-thin min-h-0 flex-1 overflow-y-auto",
        className,
      )}
    >
      <div className="mx-auto flex w-full max-w-3xl flex-col gap-7 px-4 py-6 pb-10 sm:px-6">
        {children}
        <div ref={endRef} />
      </div>
    </div>
  );
}