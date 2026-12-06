"""流式生成的关键行为测试。

覆盖两个容易出错的点：
1. 没有召回结果时必须直接拒答，且不调用 LLM；
2. 拒答标记可能被拆成多个片段，必须缓冲后才能可靠识别。
"""

from collections.abc import Iterator

from shopkeeper_brain.core.answer import AnswerStatus
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.generation.base import BaseLLM, LLMMessage
from shopkeeper_brain.generation.generator import (
    AnswerFinished,
    AnswerGenerator,
    AnswerTextDelta,
)
from shopkeeper_brain.generation.prompts import REFUSAL_ANSWER, REFUSAL_MARKER


def make_chunk(chunk_id: str = "c1") -> RetrievedChunk:
    """构造一条最小召回结果。"""
    return RetrievedChunk(
        chunk_id=chunk_id,
        text="内存安装步骤：拆后盖，插入内存条。",
        score=0.9,
        source=RecallSource.DENSE,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id="doc-1",
            chunk_index=0,
            file_name="manual.pdf",
            page_no=3,
        ),
    )


class StreamingFakeLLM(BaseLLM):
    """按预设片段流式返回的替身。"""

    def __init__(self, deltas: list[str]) -> None:
        self.deltas = deltas
        self.stream_calls = 0

    @property
    def model_name(self) -> str:
        return "fake/stream"

    def chat(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        return "".join(self.deltas)

    def stream_chat(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        self.stream_calls += 1
        yield from self.deltas


def test_stream_without_contexts_refuses_without_llm_call() -> None:
    """空上下文是确定性的无依据信号，不应浪费一次 LLM 调用。"""
    llm = StreamingFakeLLM(["不会被调用"])
    generator = AnswerGenerator(llm)

    events = list(generator.stream_generate("设备支持无线充电吗？", []))

    assert isinstance(events[0], AnswerTextDelta)
    assert events[0].text == REFUSAL_ANSWER
    assert isinstance(events[-1], AnswerFinished)
    assert events[-1].answer.status is AnswerStatus.REFUSED
    assert llm.stream_calls == 0


def test_stream_detects_refusal_marker_split_across_deltas() -> None:
    """标记被拆成多段时也要识别，不能把内部标记漏给用户。"""
    llm = StreamingFakeLLM(["INS", "UFFI", "CIENT_", "EVIDENCE"])
    generator = AnswerGenerator(llm)

    events = list(generator.stream_generate("问题", [make_chunk()]))

    text_deltas = [event.text for event in events if isinstance(event, AnswerTextDelta)]
    assert "INS" not in "".join(text_deltas)
    assert REFUSAL_MARKER not in "".join(text_deltas)
    assert isinstance(events[-1], AnswerFinished)
    assert events[-1].answer.status is AnswerStatus.REFUSED


def test_stream_builds_structured_citations_after_finish() -> None:
    """正常回答在结束后必须给出结构化引用。"""
    llm = StreamingFakeLLM(["先拆", "后盖 [1]，", "再装内存。"])
    generator = AnswerGenerator(llm)

    events = list(generator.stream_generate("怎么装内存？", [make_chunk()]))

    assert (
        "".join(event.text for event in events if isinstance(event, AnswerTextDelta))
        == "先拆后盖 [1]，再装内存。"
    )
    final = events[-1]
    assert isinstance(final, AnswerFinished)
    assert final.answer.status is AnswerStatus.ANSWERED
    assert [citation.chunk_id for citation in final.answer.citations] == ["c1"]
    assert final.answer.validate_citations() == []
