"use client";

import {
  BarChart3,
  ExternalLink,
  FileText,
  Menu,
  SlidersHorizontal,
  SquarePen,
  Trash2,
  X,
} from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { API_BASE } from "@/lib/api";
import {
  deleteConversation,
  loadConversations,
  setActiveConversation,
  startNewConversation,
  useConversations,
} from "@/lib/conversations";
import { cn } from "@/lib/utils";

const WORKSPACE_ITEMS = [
  { href: "/documents", label: "文档管理", icon: FileText },
  { href: "/debug", label: "检索调试", icon: SlidersHorizontal },
  { href: "/metrics", label: "指标报告", icon: BarChart3 },
];

/**
 * 全站外壳，布局向 ChatGPT 靠拢：左侧固定侧边栏 + 右侧内容区。
 *
 * 侧边栏从上到下分三段：新对话 → 工作区（文档管理、检索调试）→ 对话记录。
 * 工作区放在历史列表上方而不是底部：它们是两类功能（工具 vs 内容），
 * 放在上方能保证历史列表占据侧边栏的视觉主体，与 ChatGPT「工具在上、
 * 会话在下」的结构一致；底部只留 API 文档与模型信息这类低频入口。
 *
 * 移动端侧边栏变成抽屉，避免在窄屏上挤压对话内容；桌面端直接参与
 * flex 布局，内容区用 min-w-0 防止长引用把页面撑宽。
 */
export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  // 请求在途时禁用按钮，给用户明确反馈，也避免连续点击触发多次创建。
  const [creating, setCreating] = useState(false);
  // API 文档入口的地址依赖运行时主机名（见 lib/api.ts），服务端渲染阶段
  // 拿不到；先渲染占位，挂载后再填入，避免水合前后 href 不一致。
  const [docsUrl, setDocsUrl] = useState("#");
  const { items, activeId, loading, error } = useConversations();

  useEffect(() => {
    setDocsUrl(`${API_BASE}/docs`);
  }, []);

  // 列表来自后端，进入任意页面都先拉一次；并发调用在 store 内已合并。
  useEffect(() => {
    void loadConversations();
  }, []);

  // 路由变化后自动收起抽屉，否则移动端点完导航会停在半屏遮罩上。
  useEffect(() => {
    setSidebarOpen(false);
  }, [pathname]);

  const startNewChat = () => {
    if (creating) return;
    setCreating(true);
    setSidebarOpen(false);
    void startNewConversation()
      .then(() => {
        if (pathname !== "/") router.push("/");
      })
      .catch(() => {
        // 失败时 store 已写入 error 文案，侧边栏会展示；这里只保证不跳页。
      })
      .finally(() => setCreating(false));
  };

  const openConversation = (id: string) => {
    setActiveConversation(id);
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
            disabled={creating}
            className="flex h-9 w-full items-center gap-2 rounded-lg border border-border bg-background px-3 text-sm font-medium transition-colors hover:bg-muted disabled:cursor-not-allowed disabled:opacity-60"
          >
            <SquarePen className="size-4" />
            {creating ? "新建中…" : "新对话"}
          </button>
        </div>

        <div className="scrollbar-thin mt-4 flex-1 space-y-4 overflow-y-auto px-3 pb-3">
          <div className="space-y-1">
            <p className="px-2 pb-1 text-[11px] font-medium text-muted-foreground">
              工作区
            </p>
            {WORKSPACE_ITEMS.map((item) => {
              const active = pathname.startsWith(item.href);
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
          </div>

          <div className="space-y-1">
            <p className="px-2 pb-1 text-[11px] font-medium text-muted-foreground">
              对话记录
            </p>
            {loading && items.length === 0 ? (
              <p className="px-2.5 py-2 text-xs text-muted-foreground">加载中…</p>
            ) : items.length === 0 ? (
              <p className="px-2.5 py-2 text-xs text-muted-foreground">
                还没有对话
              </p>
            ) : (
              items.map((conversation) => {
                const title = conversation.title || "新对话";
                const active = conversation.id === activeId && pathname === "/";
                return (
                  <div key={conversation.id} className="group relative">
                    <button
                      type="button"
                      onClick={() => openConversation(conversation.id)}
                      aria-current={active ? "page" : undefined}
                      className={cn(
                        "flex h-9 w-full items-center rounded-lg px-2.5 pr-8 text-left text-sm transition-colors",
                        active
                          ? "bg-black/[0.06] font-medium text-foreground"
                          : "text-muted-foreground hover:bg-black/[0.04] hover:text-foreground",
                      )}
                    >
                      <span className="truncate">{title}</span>
                    </button>
                    <button
                      type="button"
                      aria-label={`删除对话：${title}`}
                      onClick={() => deleteConversation(conversation.id)}
                      className="absolute top-1/2 right-1 hidden size-7 -translate-y-1/2 items-center justify-center rounded-md text-muted-foreground transition-colors group-hover:flex hover:bg-black/[0.06] hover:text-rose-600"
                    >
                      <Trash2 className="size-3.5" />
                    </button>
                  </div>
                );
              })
            )}
            {error && (
              <p className="px-2.5 py-1 text-[11px] leading-5 text-rose-600">
                {error}
              </p>
            )}
          </div>
        </div>

        <div className="border-t border-border p-3">
          <a
            href={docsUrl}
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
  const item = WORKSPACE_ITEMS.find(({ href }) => pathname.startsWith(href));
  return item?.label ?? "对话";
}