"""递归切分器的单元测试。

覆盖重点：
- 切分长度上限必须被遵守，否则嵌入模型会静默截断。
- `heading_path` 与 `page_no` 必须由结构推导，而不是空值或固定值。
- 短节合并后不能产生大量几十字的碎片（阶段 1 实测过这个坑）。
- 参数不自洽时必须显式报错，而不是在运行中死循环。
"""

import pytest

from shopkeeper_brain.chunking.recursive import RecursiveChunker
from shopkeeper_brain.core.document import (
    DocumentMetadata,
    ParsedDocument,
    ParsedPage,
)
from shopkeeper_brain.core.enums import ParseMethod, SectionType


def _document(markdown: str, page_offsets: tuple[int, ...]) -> ParsedDocument:
    """构造测试用解析产物。"""
    return ParsedDocument(
        file_name="测试手册.pdf",
        file_hash="hash",
        pages=tuple(
            ParsedPage(page_no=index + 1, text="") for index in range(len(page_offsets))
        ),
        markdown=markdown,
        page_offsets=page_offsets,
        parse_method=ParseMethod.PYMUPDF,
        char_count=len(markdown),
    )


def _metadata(doc_id: str = "doc-1") -> DocumentMetadata:
    """构造最小文档元数据。"""
    return DocumentMetadata(
        doc_id=doc_id,
        file_hash="hash",
        content_hash="content",
        file_names=("测试手册.pdf",),
    )


def test_empty_document_returns_no_chunks() -> None:
    """空文档返回空列表而不是抛异常。"""
    document = _document("", (0,))
    assert RecursiveChunker().chunk(document, _metadata()) == []


def test_chunks_respect_size_limit_and_ids() -> None:
    """每个 chunk 不超过 chunk_size，ID 按顺序生成。"""
    text = "内存条安装前请断开电源并释放静电。" * 40
    document = _document(text, (0,))
    chunks = RecursiveChunker(chunk_size=100, chunk_overlap=20).chunk(
        document, _metadata()
    )

    assert len(chunks) > 1
    assert all(chunk.metadata.char_count <= 100 for chunk in chunks)
    assert all(chunk.metadata.char_count == len(chunk.text) for chunk in chunks)
    assert [chunk.metadata.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert chunks[0].metadata.chunk_id == "doc-1_c0000"


def test_heading_path_comes_from_structure() -> None:
    """heading_path 来自 Markdown 标题结构。"""
    markdown = "## 3.2 硬件安装\n\n" + "内存条安装前请断开电源。" * 8
    document = _document(markdown, (0,))

    chunks = RecursiveChunker(chunk_size=120, chunk_overlap=20).chunk(
        document, _metadata()
    )

    assert chunks[0].metadata.heading_path == "3.2 硬件安装"


def test_page_mapping_from_offsets() -> None:
    """页码由 chunk 起始偏移与页偏移表推导，不靠猜。"""
    page_one = "## 3.2 硬件安装\n" + "甲" * 300 + "\n\n"
    page_two = "## 3.3 故障排查\n" + "乙" * 300
    document = _document(page_one + page_two, (0, len(page_one)))

    chunks = RecursiveChunker(chunk_size=100, chunk_overlap=20).chunk(
        document, _metadata()
    )

    page_numbers = {chunk.metadata.page_no for chunk in chunks}
    assert page_numbers == {1, 2}
    second_page_chunks = [chunk for chunk in chunks if chunk.metadata.page_no == 2]
    assert any("乙" in chunk.text for chunk in second_page_chunks)


def test_short_sections_are_merged() -> None:
    """连续短节应合并进同一个 chunk，避免碎片化。"""
    markdown = "\n".join(f"## 小节{index}\n\n这是一行说明。" for index in range(10))
    document = _document(markdown, (0,))
    chunks = RecursiveChunker(chunk_size=500, chunk_overlap=80).chunk(
        document, _metadata()
    )

    assert len(chunks) == 1


def test_table_and_warning_section_types() -> None:
    """版面类型能区分表格与警告。"""
    document = _document(
        "| 型号 | 电压 | 电流 |\n| --- | --- | --- |\n| UT196 | 20V | 10A |",
        (0,),
    )
    table_chunks = RecursiveChunker().chunk(document, _metadata())
    assert table_chunks[0].metadata.section_type is SectionType.TABLE

    warning_document = _document("## 安全警告\n\n警告：带电操作可能导致电击。", (0,))
    warning_chunks = RecursiveChunker().chunk(warning_document, _metadata())
    assert warning_chunks[0].metadata.section_type is SectionType.WARNING


def test_invalid_parameters_raise() -> None:
    """参数不自洽时立即报错。"""
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=0)
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=100)
