"use client";

import { useSyncExternalStore } from "react";

import {
  createConversation as createConversationApi,
  deleteConversation as deleteConversationApi,
  describeError,
  listConversations,
  replaceMessages,
} from "@/lib/api";
import type { ConversationSummary } from "@/lib/types";

/**
 * 对话记录的客户端状态。
 *
 * 数据源是后端 PostgreSQL（`/api/v1/conversations`），这里只维护一份进程内
 * 快照供侧边栏与对话页共享。用模块级外部 store + `useSyncExternalStore`
 * 而不是 React Context：侧边栏与对话页没有父子关系，提升到 Context 会让
 * 每条消息增量都触发整棵树重渲染。
 *
 * 仍然保留 localStorage，但**只存当前选中的会话 ID**：列表与消息以服务端
 * 为准，本地只记住「上次看到哪一条」，刷新后不会跳回最新对话。
 */
interface ConversationState {
  items: ConversationSummary[];
  activeId: string;
  loading: boolean;
  error: string;
}

const ACTIVE_KEY = "shopkeeper:active-conversation";
const EMPTY: ConversationState = {
  items: [],
  activeId: "",
  loading: true,
  error: "",
};

let snapshot: ConversationState = EMPTY;
const listeners = new Set<() => void>();
let loadPromise: Promise<void> | null = null;
// 新建请求也必须合并：用户连点「新对话」时，多个调用共享同一个 POST，
// 否则后端会在几百毫秒内收到多次创建，留下多条空会话。
let createPromise: Promise<string> | null = null;

function emit(next: ConversationState): void {
  snapshot = next;
  listeners.forEach((listener) => listener());
}

function getSnapshot(): ConversationState {
  return snapshot;
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function readActiveId(): string {
  if (typeof window === "undefined") return "";
  return window.localStorage.getItem(ACTIVE_KEY) ?? "";
}

function writeActiveId(id: string): void {
  if (typeof window === "undefined") return;
  if (id) window.localStorage.setItem(ACTIVE_KEY, id);
  else window.localStorage.removeItem(ACTIVE_KEY);
}

function setActive(id: string): void {
  writeActiveId(id);
  emit({ ...snapshot, activeId: id });
}

/** 订阅对话列表。 */
export function useConversations(): ConversationState {
  return useSyncExternalStore(subscribe, getSnapshot, () => EMPTY);
}

/**
 * 拉取对话列表。
 *
 * 并发调用共享同一个请求：对话页挂载与侧边栏渲染都会触发，没有这层合并
 * 会在首屏连发两次同样的列表请求。
 */
export function loadConversations(): Promise<void> {
  loadPromise ??= (async () => {
    try {
      const data = await listConversations();
      // 本地记住的会话可能已被删除（例如在另一台设备上删的），
      // 只有确实存在于列表里才恢复，否则交给 ensureConversation 兜底。
      const remembered = readActiveId();
      const activeId =
        snapshot.activeId ||
        (data.items.some((item) => item.id === remembered) ? remembered : "");
      emit({
        items: data.items,
        activeId,
        loading: false,
        error: "",
      });
    } catch (cause) {
      emit({
        ...snapshot,
        loading: false,
        // 列表加载失败不阻塞输入：对话页仍可创建新会话，只是看不到历史。
        error: describeError(cause),
      });
    } finally {
      loadPromise = null;
    }
  })();
  return loadPromise;
}

/**
 * 保证当前有一条可用会话。
 *
 * 优先复用已有的空会话而不是每次新建：React 开发模式下 effect 会执行两次，
 * 直接创建会在数据库里留下多条空记录。
 */
export async function ensureConversation(): Promise<string> {
  if (snapshot.activeId) return snapshot.activeId;

  if (snapshot.items.length === 0 && snapshot.loading) {
    await loadConversations();
    // 列表加载会从 localStorage 恢复上次选中的会话，必须重新检查：
    // 否则会跳过它，转而复用列表里第一个空会话，刷新后就「换了对话」。
    if (snapshot.activeId) return snapshot.activeId;
  }
  const reusable = snapshot.items.find((item) => item.message_count === 0);
  if (reusable) {
    setActive(reusable.id);
    return reusable.id;
  }
  return createConversation();
}

/**
 * 新建对话并设为当前会话。
 *
 * 并发调用共享同一个请求。FastAPI 的创建接口本身没有幂等键，前端必须在
 * 入口处合并，否则连点按钮就会生成多条空记录。
 */
export async function createConversation(): Promise<string> {
  if (createPromise) return createPromise;
  createPromise = (async () => {
    const data = await createConversationApi();
    const now = new Date().toISOString();
    const item: ConversationSummary = {
      id: data.conversation_id,
      title: "",
      created_at: now,
      updated_at: now,
      message_count: 0,
    };
    emit({
      items: [item, ...snapshot.items],
      activeId: item.id,
      loading: false,
      error: "",
    });
    writeActiveId(item.id);
    return item.id;
  })();
  try {
    return await createPromise;
  } finally {
    createPromise = null;
  }
}

/**
 * 「新对话」按钮的入口：优先复用当前空会话或列表里的空会话。
 *
 * 只复用 message_count=0 的记录，不碰已有内容的对话。这样连续点击不会
 * 每次都在数据库里新增一条空记录；若确实没有空会话，才走一次创建请求。
 */
export async function startNewConversation(): Promise<string> {
  const active = snapshot.items.find((item) => item.id === snapshot.activeId);
  if (active && active.message_count === 0) return active.id;

  const reusable = snapshot.items.find((item) => item.message_count === 0);
  if (reusable) {
    setActive(reusable.id);
    return reusable.id;
  }
  return createConversation();
}

export function setActiveConversation(id: string): void {
  setActive(id);
}

/**
 * 回写消息。
 *
 * 返回错误文案（空字符串表示成功）而不是抛异常：调用方只关心「要不要提示」，
 * 而消息已经显示在界面上了，保存失败不应该让使用者觉得问答坏了。
 */
export async function saveMessages(
  conversationId: string,
  messages: Array<{
    id: string;
    role: string;
    parts: Array<Record<string, unknown>>;
  }>,
): Promise<string> {
  try {
    const data = await replaceMessages(conversationId, messages);
    const updatedAt = new Date().toISOString();
    emit({
      ...snapshot,
      items: snapshot.items
        .map((item) =>
          item.id === conversationId
            ? {
                ...item,
                title: data.title || item.title,
                message_count: data.message_count,
                updated_at: updatedAt,
              }
            : item,
        )
        .sort((a, b) => b.updated_at.localeCompare(a.updated_at)),
      error: "",
    });
    return "";
  } catch (cause) {
    const message = `对话保存失败：${describeError(cause)}`;
    emit({ ...snapshot, error: message });
    return message;
  }
}

/** 删除对话。当前会话被删时自动清空选择，由对话页补一条新的。 */
export async function deleteConversation(id: string): Promise<void> {
  try {
    await deleteConversationApi(id);
    const items = snapshot.items.filter((item) => item.id !== id);
    const activeId = snapshot.activeId === id ? "" : snapshot.activeId;
    if (!activeId) writeActiveId("");
    emit({ ...snapshot, items, activeId, error: "" });
  } catch (cause) {
    emit({ ...snapshot, error: `删除对话失败：${describeError(cause)}` });
  }
}