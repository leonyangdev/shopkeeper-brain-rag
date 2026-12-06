r"""AI SDK UI Message Stream Protocol 编码。

职责：只负责把「某一类消息」编码成 SSE 帧字符串，不含任何业务判断。

在分层中的位置：api/stream/ 的协议层。`adapter.py` 决定发什么帧，
本模块决定帧长什么样。

设计要点：
- **帧类型与字段名是外部契约**：`text-start` / `text-delta` / `text-end` /
  `data-<name>` / `finish` / `[DONE]` 由 AI SDK 的前端解析器定义，
  写错一个字段就会表现为「前端收不到消息」，而不是报错。集中在这里，
  升级 AI SDK 时只需要改一个文件。
- **JSON 用 `ensure_ascii=False`**：中文答案如果转成 `\uXXXX`，帧体积会
  膨胀数倍，也不利于用 curl 排查。
- **结束必须发 `data: [DONE]`**：前端据此关闭流。只发 `finish` 帧
  在部分版本里会让 `useChat` 一直停留在 streaming 状态。
"""

import json
from typing import Any

# SSE 的终止帧。它不是 JSON，不能走 encode_frame。
DONE_FRAME = "data: [DONE]\n\n"


def encode_frame(payload: dict[str, Any]) -> str:
    """把一帧 JSON 编码成 SSE 事件。

    Args:
        payload: 帧内容，必须含 `type` 字段。

    Returns:
        `data: {...}\n\n` 形式的字符串。
    """
    body = json.dumps(payload, ensure_ascii=False, default=str)
    return f"data: {body}\n\n"


class UIStreamWriter:
    """按 AI SDK 协议生成各类帧。

    有状态的部分只有「文本部件是否已经开启」，避免重复发 `text-start`。
    其余方法都是纯函数式的，输入参数、返回帧字符串。
    """

    def __init__(self, message_id: str) -> None:
        """初始化。

        Args:
            message_id: 本次助手消息的 ID。前端用它把流式片段归到同一条消息。
        """
        self._message_id = message_id

    def start(self) -> str:
        """消息开始帧。"""
        return encode_frame({"type": "start", "messageId": self._message_id})

    def reasoning(self, text: str, *, part_id: str = "reasoning-0") -> list[str]:
        """把一段检索过程说明编码成 reasoning 三帧。

        前端 AI Elements 的 `Reasoning` 组件消费 `reasoning` 部件。
        这里用一次性文本，而不是逐 token 推送 —— 检索过程是结构化结果，
        没有「正在思考」的逐字过程。
        """
        return [
            encode_frame({"type": "reasoning-start", "id": part_id}),
            encode_frame({"type": "reasoning-delta", "id": part_id, "delta": text}),
            encode_frame({"type": "reasoning-end", "id": part_id}),
        ]

    def text_start(self, *, part_id: str = "text-0") -> str:
        """文本部件开始帧。"""
        return encode_frame({"type": "text-start", "id": part_id})

    def text_delta(self, delta: str, *, part_id: str = "text-0") -> str:
        """文本增量帧。"""
        return encode_frame({"type": "text-delta", "id": part_id, "delta": delta})

    def text_end(self, *, part_id: str = "text-0") -> str:
        """文本部件结束帧。"""
        return encode_frame({"type": "text-end", "id": part_id})

    def data(self, name: str, payload: dict[str, Any]) -> str:
        """自定义数据部件帧。

        帧类型是 `data-<name>`，前端在 `message.parts` 里看到的是
        `{type: "data-<name>", data: payload}`。
        """
        return encode_frame({"type": f"data-{name}", "data": payload})

    def error(self, message: str) -> str:
        """错误帧。前端 `useChat` 会把它放进 `error`。"""
        return encode_frame({"type": "error", "errorText": message})

    def finish(self, finish_reason: str = "stop") -> str:
        """结束帧。"""
        return encode_frame({"type": "finish", "finishReason": finish_reason})

    @staticmethod
    def done() -> str:
        """SSE 终止帧。"""
        return DONE_FRAME
