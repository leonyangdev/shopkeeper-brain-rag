"""Qwen2.5-VL 输出解析的单测。

不加载真实模型：模型输出格式的稳定性由提示词与解析降级共同决定，
这里只验证「合法 JSON / 带代码围栏 JSON / 纯文本」三种形态都能得到可用结果。
"""

from shopkeeper_brain.image_processing.qwen_vl_describer import parse_description


def test_parse_description_reads_json() -> None:
    description = parse_description(
        '{"title": "内存条安装位置", "description": "图中标注了内存插槽与防呆缺口。"}'
    )

    assert description.title == "内存条安装位置"
    assert "防呆缺口" in description.description


def test_parse_description_strips_code_fence() -> None:
    description = parse_description(
        '```json\n{"title": "设备背板接口", "description": "包含电源、HDMI 与网口。"}\n```'
    )

    assert description.title == "设备背板接口"
    assert "HDMI" in description.description


def test_parse_description_falls_back_to_plain_text() -> None:
    description = parse_description("设备接口示意图\n左侧为电源接口，右侧为网口。")

    assert description.title == "设备接口示意图"
    assert "电源接口" in description.description


def test_parse_description_handles_empty_output() -> None:
    description = parse_description("")

    assert description.title == "图片"
    assert description.description == ""
