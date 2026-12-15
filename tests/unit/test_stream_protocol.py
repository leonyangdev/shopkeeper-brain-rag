"""AI SDK 流式协议编码的单元测试。

协议是外部契约：字段名或帧顺序错了，前端只会表现为「收不到消息」。
这里把每个帧的形状固定下来，避免后续改代码时不小心破坏协议。
"""

import json

from shopkeeper_brain.api.stream.protocol import (
    DONE_FRAME,
    UIStreamWriter,
    encode_frame,
)
from shopkeeper_brain.api.stream.trace import _stage_frame
from shopkeeper_brain.pipeline.rag import RerankCompleted


def parse(frame: str) -> dict:
    """从 SSE 帧中还原 JSON。"""
    assert frame.startswith("data: ")
    assert frame.endswith("\n\n")
    return json.loads(frame[len("data: ") :].strip())


def test_encode_frame_keeps_chinese_readable() -> None:
    """中文不应被转义成 \\uXXXX，否则帧体积翻倍且难以用 curl 排查。"""
    frame = encode_frame({"type": "text-delta", "delta": "内存安装"})

    assert "内存安装" in frame
    assert parse(frame)["delta"] == "内存安装"


def test_trace_keeps_model_ranks_beyond_final_cutoff() -> None:
    """仅发送最终榜无法区分未送评与被模型排到后面，完整名次只需传 ID。"""
    event = RerankCompleted(
        chunks=(),
        candidates=2,
        applied=True,
        elapsed_ms=2,
        attempt=2,
        input_ids=("first", "second"),
        semantic_ids=("second", "first"),
    )
    frame = parse(_stage_frame(event))
    assert frame["attempt"] == 2
    assert frame["payload"]["input_chunk_ids"] == ["first", "second"]
    assert frame["payload"]["semantic_chunk_ids"] == ["second", "first"]
    empty = parse(_stage_frame(RerankCompleted((), 0, False, 0)))
    assert empty["payload"]["semantic_chunk_ids"] is None


def test_writer_emits_start_and_finish_frames() -> None:
    """开始与结束帧必须带正确类型。"""
    writer = UIStreamWriter("msg_1")

    assert parse(writer.start()) == {"type": "start", "messageId": "msg_1"}
    assert parse(writer.finish()) == {"type": "finish", "finishReason": "stop"}


def test_writer_emits_text_frames_in_order() -> None:
    """文本片段必须由 start / delta / end 三段包起来。"""
    writer = UIStreamWriter("msg_1")
    frames = [
        parse(writer.text_start()),
        parse(writer.text_delta("你好")),
        parse(writer.text_end()),
    ]

    assert [frame["type"] for frame in frames] == [
        "text-start",
        "text-delta",
        "text-end",
    ]
    assert frames[1]["delta"] == "你好"


def test_writer_emits_custom_data_part() -> None:
    """自定义数据部件类型必须是 `data-<name>`。"""
    writer = UIStreamWriter("msg_1")
    frame = parse(writer.data("citations", {"citations": []}))

    assert frame == {
        "type": "data-citations",
        "data": {"citations": []},
    }


def test_writer_emits_reasoning_triplet() -> None:
    """检索过程用 reasoning 三帧表达。"""
    writer = UIStreamWriter("msg_1")
    frames = [parse(frame) for frame in writer.reasoning("检索到 3 条")]

    assert [frame["type"] for frame in frames] == [
        "reasoning-start",
        "reasoning-delta",
        "reasoning-end",
    ]
    assert frames[1]["delta"] == "检索到 3 条"


def test_done_frame_is_not_json() -> None:
    """终止帧是固定字符串，不能被 JSON 解析。"""
    assert DONE_FRAME == "data: [DONE]\n\n"
