"use client";

import {
  ExternalLink,
  FileText,
  Menu,
  MessagesSquare,
  SlidersHorizontal,
  SquarePen,
  X,
} from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { API_BASE } from "@/lib/api";
import { NEW_CHAT_EVENT } from "@/lib/events";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { href: "/", label: "对话", icon: MessagesSquare },
  { href: "/documents", label: "文档管理", icon: FileText },
  { href: "/debug", label: "检索调试", icon: SlidersHorizontal },
];

/**
 * 全站外壳，布局向 ChatGPT 靠拢：左侧固定侧边栏 + 右侧内容区。
 *
 * 移动端侧边栏变成抽屉，避免在窄屏上挤压对话内容；桌面端直接参与
 * flex 布局，内容区用 min-w-0 防止长引用把页面撑宽。
 */
export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [sidebarOpen, setSidebarOpen] = useState(false);

  // 路由变化后自动收起抽屉，否则移动端点完导航会停在半屏遮罩上。
  useEffect(() => {
    setSidebarOpen(false);
  }, [pathname]);

  const startNewChat = () => {
    // 已经位于对话页时，路由不会重新挂载，靠事件清空 useChat 的消息状态。
    window.dispatchEvent(new Event(NEW_CHAT_EVENT));
    setSidebarOpen(false);
    if (pathname !== "/") router.push("/");
  };

  return (
    <div className="flex h-dvh overflow-hidden bg-background text-foreground">
      {sidebarOpen && (
        <button
          type="button"
          aria-label="关闭侧边栏"
          className="fixed inset-0 z-30 bg-black/20 backdrop-blur-[2px] lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-40 flex w-[260px] flex-col border-r border-border bg-sidebar transition-transform duration-200 ease-out lg:static lg:z-auto lg:translate-x-0",
          sidebarOpen ? "translate-x-0" : "-translate-x-full",
        )}
      >
        <div className="flex h-14 items-center gap-2 px-3">
          <Link
            href="/"
            className="flex min-w-0 items-center gap-2 rounded-lg px-1 py-1 transition-colors hover:bg-black/[0.04]"
          >
            <span className="flex size-7 items-center justify-center rounded-lg bg-foreground text-[11px] font-semibold text-background">
              智
            </span>
            <span className="truncate text-sm font-semibold">掌柜智库</span>
            <span className="text-[11px] text-muted-foreground">RAG</span>
          </Link>
          <button
            type="button"
            aria-label="关闭侧边栏"
            className="ml-auto inline-flex size-8 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-black/[0.04] hover:text-foreground lg:hidden"
            onClick={() => setSidebarOpen(false)}
          >
            <X className="size-4" />
          </button>
        </div>

        <div className="px-3 pt-1">
          <button
            type="button"
            onClick={startNewChat}
            className="flex h-9 w-full items-center gap-2 rounded-lg border border-border bg-background px-3 text-sm font-medium transition-colors hover:bg-muted"
          >
            <SquarePen className="size-4" />
            新对话
          </button>
        </div>

        <nav className="mt-5 flex-1 space-y-1 overflow-y-auto px-3">
          <p className="px-2 pb-1 text-[11px] font-medium text-muted-foreground">
            工作区
          </p>
          {NAV_ITEMS.map((item) => {
            const active =
              item.href === "/"
                ? pathname === "/"
                : pathname.startsWith(item.href);
            const Icon = item.icon;
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "flex h-9 items-center gap-2.5 rounded-lg px-2.5 text-sm transition-colors",
                  active
                    ? "bg-black/[0.06] font-medium text-foreground"
                    : "text-muted-foreground hover:bg-black/[0.04] hover:text-foreground",
                )}
              >
                <Icon className="size-4" />
                {item.label}
              </Link>
            );
          })}
        </nav>

        <div className="border-t border-border p-3">
          <a
            href={`${API_BASE}/docs`}
            target="_blank"
            rel="noreferrer"
            className="flex h-9 items-center gap-2.5 rounded-lg px-2.5 text-sm text-muted-foreground transition-colors hover:bg-black/[0.04] hover:text-foreground"
          >
            <ExternalLink className="size-4" />
            API 文档
          </a>
          <p className="px-2.5 pt-2 text-[11px] text-muted-foreground">
            BGE-M3 · DeepSeek
          </p>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center gap-2 border-b border-border px-3 lg:hidden">
          <button
            type="button"
            aria-label="打开侧边栏"
            className="inline-flex size-8 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
            onClick={() => setSidebarOpen(true)}
          >
            <Menu className="size-4" />
          </button>
          <Link href="/" className="flex items-center gap-2">
            <span className="flex size-6 items-center justify-center rounded-md bg-foreground text-[10px] font-semibold text-background">
              智
            </span>
            <span className="text-sm font-semibold">掌柜智库</span>
          </Link>
          <span className="ml-auto text-xs text-muted-foreground">
            {currentPageLabel(pathname)}
          </span>
        </header>
        <main className="flex min-h-0 flex-1 flex-col">{children}</main>
      </div>
    </div>
  );
}

function currentPageLabel(pathname: string): string {
  const item = NAV_ITEMS.find(({ href }) =>
    href === "/" ? pathname === "/" : pathname.startsWith(href),
  );
  return item?.label ?? "掌柜智库";
}