"""查询改写与 HyDE 的单元测试。

覆盖重点：输出清洗、失败回退原始问题、过短 HyDE 回退。
这些降级路径是「开关打开也不会让系统不可用」的保证。
"""

import pytest

from shopkeeper_brain.exceptions import GenerationError
from shopkeeper_brain.generation.base import BaseLLM, LLMMessage
from shopkeeper_brain.query.hypothetical_document import (
    HypotheticalDocumentGenerator,
)
from shopkeeper_brain.query.llm_rewriter import LLMQueryRewriter


class FakeLLM(BaseLLM):
    """返回固定文本或抛错的 LLM 替身。"""

    def __init__(self, reply: str = "", *, error: bool = False) -> None:
        self._reply = reply
        self._error = error
        self.calls: list[list[LLMMessage]] = []

    @property
    def model_name(self) -> str:
        return "fake-llm"

    def chat(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append(messages)
        if self._error:
            raise GenerationError("模拟 LLM 失败")
        return self._reply


def test_rewriter_removes_label_and_truncates_to_first_line() -> None:
    """模型输出带标签和多行候选时，只取第一行有效查询。"""
    rewriter = LLMQueryRewriter(FakeLLM("改写后：G540 笔记本如何安装内存？\n备选：..."))

    assert rewriter.rewrite("G540 怎么加内存") == "G540 笔记本如何安装内存？"


def test_rewriter_falls_back_on_llm_error() -> None:
    """LLM 失败时用原问题继续检索，而不是抛错。"""
    rewriter = LLMQueryRewriter(FakeLLM(error=True))

    assert rewriter.rewrite("原始问题") == "原始问题"


def test_rewriter_falls_back_on_empty_output() -> None:
    """模型返回空白时回退原问题。"""
    rewriter = LLMQueryRewriter(FakeLLM("   "))

    assert rewriter.rewrite("原始问题") == "原始问题"


def test_rewriter_skips_blank_question_without_calling_llm() -> None:
    """空白问题不应浪费一次 LLM 调用。"""
    llm = FakeLLM("不该被调用")
    rewriter = LLMQueryRewriter(llm)

    assert rewriter.rewrite("  ") == "  "
    assert llm.calls == []


def test_hyde_returns_cleaned_paragraph() -> None:
    """HyDE 应保留多行段落并拼成一段。"""
    paragraph = (
        "当设备提示内存不足时，可先关闭后台应用。"
        "若需要扩展内存，请确认机型支持的内存规格，"
        "并按说明书步骤断开电源后安装。"
    )
    generator = HypotheticalDocumentGenerator(FakeLLM(paragraph))

    assert generator.generate("怎么加内存") == paragraph


def test_hyde_falls_back_when_output_too_short() -> None:
    """过短输出通常是拒答或空段落，没有检索价值。"""
    generator = HypotheticalDocumentGenerator(FakeLLM("无法回答"))

    assert generator.generate("怎么加内存") == "怎么加内存"


def test_hyde_falls_back_on_llm_error() -> None:
    """LLM 失败时回退原问题。"""
    generator = HypotheticalDocumentGenerator(FakeLLM(error=True))

    assert generator.generate("原始问题") == "原始问题"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("```\nG540 内存安装\n```", "G540 内存安装"),
        ("“G540 内存安装”", "G540 内存安装"),
        ("查询：G540 内存安装", "G540 内存安装"),
    ],
)
def test_rewriter_cleanup_variants(raw: str, expected: str) -> None:
    """代码块、引号、标签都应被清洗掉。"""
    assert LLMQueryRewriter(FakeLLM(raw)).rewrite("问题") == expected
