/**
 * 跨组件的轻量事件名。
 *
 * 「新对话」按钮在侧边栏，而消息状态在对话页的 useChat 里。两者没有
 * 父子关系，用自定义事件通知对话页清空消息，比把整个聊天状态提升到
 * 全局 Provider 更轻。
 */
export const NEW_CHAT_EVENT = "shopkeeper:new-chat";