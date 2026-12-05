"""引用映射与答案生成的单元测试。

覆盖重点：编号到 chunk 的映射、越界引用告警、拒答识别。
这些行为直接决定「答案可溯源」与「out_of_scope 必须拒答」两条验收标准。
"""

from shopkeeper_brain.core.answer import AnswerStatus
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.generation.base import BaseLLM, LLMMessage
from shopkeeper_brain.generation.citation import CitationBuilder
from shopkeeper_brain.generation.generator import AnswerGenerator
from shopkeeper_brain.generation.prompts import REFUSAL_ANSWER, REFUSAL_MARKER


def make_chunk(
    chunk_id: str,
    *,
    file_name: str = "manual.pdf",
    page_no: int = 1,
    text: str = "示例内容",
) -> RetrievedChunk:
    """构造一条召回结果。"""
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=0.9,
        source=RecallSource.DENSE,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id="doc-1",
            chunk_index=0,
            file_name=file_name,
            page_no=page_no,
        ),
    )


class FakeLLM(BaseLLM):
    """记录调用次数并返回固定文本的替身。"""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "fake/model"

    def chat(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls += 1
        return self.reply


def test_citation_builder_maps_numbers_to_chunks() -> None:
    """正文中的 `[n]` 必须映射到第 n 条参考资料的元数据。"""
    chunks = [
        make_chunk("c1", file_name="G540.pdf", page_no=12),
        make_chunk("c2", file_name="S540.pdf", page_no=8),
    ]
    result = CitationBuilder().build("先拆后盖 [2]，再装内存 [1]。", chunks)

    assert [citation.index for citation in result.citations] == [1, 2]
    assert result.citations[0].file_name == "G540.pdf"
    assert result.citations[0].page_no == 12
    assert result.citations[1].file_name == "S540.pdf"
    assert result.invalid_indices == ()
    assert result.unused_indices == ()


def test_citation_builder_reports_out_of_range_numbers() -> None:
    """引用不存在的编号是幻觉信号，必须单独暴露而不是静默丢弃。"""
    result = CitationBuilder().build("见 [9]。", [make_chunk("c1")])

    assert result.citations == ()
    assert result.invalid_indices == (9,)


def test_citation_builder_reports_unused_chunks() -> None:
    """没用到的参考资料应进入诊断字段。"""
    result = CitationBuilder().build(
        "只用了第一条 [1]。",
        [
            make_chunk("c1"),
            make_chunk("c2"),
        ],
    )

    assert [citation.index for citation in result.citations] == [1]
    assert result.unused_indices == (2,)


def test_generator_returns_answer_with_structured_citations() -> None:
    """正常回答应带结构化引用。"""
    llm = FakeLLM("内存安装步骤见 [1]。")
    generator = AnswerGenerator(llm)

    answer = generator.generate("怎么装内存？", [make_chunk("c1", page_no=12)])

    assert answer.status is AnswerStatus.ANSWERED
    assert not answer.is_refused
    assert [citation.chunk_id for citation in answer.citations] == ["c1"]
    assert answer.validate_citations() == []


def test_generator_turns_refusal_marker_into_refused_answer() -> None:
    """模型输出拒答标记时，必须转成结构化拒答。"""
    llm = FakeLLM(REFUSAL_MARKER)
    generator = AnswerGenerator(llm)

    answer = generator.generate("设备支持无线充电吗？", [make_chunk("c1")])

    assert answer.status is AnswerStatus.REFUSED
    assert answer.text == REFUSAL_ANSWER
    assert answer.citations == ()


def test_generator_refuses_without_calling_llm_when_no_context() -> None:
    """没有召回结果时直接拒答，不为幻觉付 API 费用。"""
    llm = FakeLLM("不应该被调用")
    generator = AnswerGenerator(llm)

    answer = generator.generate("无依据的问题", [])

    assert answer.status is AnswerStatus.REFUSED
    assert answer.refused_reason
    assert llm.calls == 0
