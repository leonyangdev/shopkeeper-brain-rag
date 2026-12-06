"""最佳实践切片策略的单元测试。

覆盖重点：
- 标题层级必须来自 Markdown 结构，而不是固定值；
- 超长章节必须被切到长度上限以内，并写 part 序号；
- 相邻切片之间必须有重叠，避免语义在边界处断裂；
- 同父标题的短碎片必须被合并，不能产生大量几十字的无效切片；
- 页码必须由偏移推导，不能整篇都记成第 1 页。
"""

from shopkeeper_brain.chunking.best_practice import BestPracticeChunker
from shopkeeper_brain.core.document import (
    DocumentMetadata,
    ParsedDocument,
    ParsedPage,
)
from shopkeeper_brain.core.enums import ParseMethod, SectionType


def _document(
    markdown: str,
    page_offsets: tuple[int, ...] = (0,),
) -> ParsedDocument:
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
    assert BestPracticeChunker().chunk(_document(""), _metadata()) == []


def test_heading_path_and_extra_metadata() -> None:
    """标题路径与 title / parent_title / file_title 必须写入元数据。"""
    markdown = (
        "# 万用表手册\n\n## 第一章 基本介绍\n\n### 1.1 安装\n\n安装前请断开电源。"
    )
    chunks = BestPracticeChunker(
        chunk_size=300,
        chunk_overlap=30,
        min_chunk_size=0,
    ).chunk(_document(markdown), _metadata())

    paths = [chunk.metadata.heading_path for chunk in chunks]
    assert "万用表手册 > 第一章 基本介绍 > 1.1 安装" in paths

    target = next(
        chunk for chunk in chunks if chunk.metadata.heading_path.endswith("1.1 安装")
    )
    assert target.metadata.extra["title"] == "万用表手册 > 第一章 基本介绍 > 1.1 安装"
    assert target.metadata.extra["parent_title"] == "1.1 安装"
    assert target.metadata.extra["file_title"] == "测试手册"
    # 标题行保留在正文里（与参考脚本 strip_headers=False 一致）。
    assert "### 1.1 安装" in target.text


def test_long_section_is_split_with_limit_and_parts() -> None:
    """超长章节被切成多块，每块不超上限，并写入连续 part 序号。"""
    body = "内存条安装前请断开电源并释放静电。" * 30
    markdown = "## 1.1 内存安装\n\n" + body
    chunks = BestPracticeChunker(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=0,
    ).chunk(_document(markdown), _metadata())

    assert len(chunks) > 1
    assert all(chunk.metadata.char_count <= 100 for chunk in chunks)
    assert all(chunk.metadata.char_count == len(chunk.text) for chunk in chunks)
    expected_parts = [str(index) for index in range(1, len(chunks) + 1)]
    assert [chunk.metadata.extra["part"] for chunk in chunks] == expected_parts


def test_neighbouring_chunks_overlap() -> None:
    """相邻切片共享重叠片段，避免边界处丢语义。"""
    body = "内存条安装前请断开电源并释放静电。" * 30
    chunks = BestPracticeChunker(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=0,
    ).chunk(_document("## 1.1 内存安装\n\n" + body), _metadata())

    assert len(chunks) > 2
    # 标题与超长正文按分隔符分开后，正文块之间保留重叠。
    # 跳过第 0 块（只含标题行），用两个正文块验证。
    overlap = chunks[1].text[-17:]
    assert chunks[1].text.endswith(overlap)
    assert chunks[2].text.startswith(overlap)


def test_trailing_short_fragment_is_merged_backward() -> None:
    """同父标题的尾部短碎片应回并到前一块，而不是单独成块。"""
    body = ("甲" * 95 + "。") * 3 + "尾巴。"
    chunks = BestPracticeChunker(
        chunk_size=100,
        chunk_overlap=0,
        min_chunk_size=80,
    ).chunk(_document("## 1.1 安装\n\n" + body), _metadata())

    assert len(chunks) == 3
    assert chunks[-1].text.endswith("尾巴。")
    assert all(chunk.text != "尾巴。" for chunk in chunks)


def test_heading_only_block_merges_into_child_section() -> None:
    """只有标题、没有正文的章节应并入子章节，而不是单独成块。"""
    markdown = "## 第二章\n\n### 2.1 电压测量\n\n电压测量需要并联表笔。"
    chunks = BestPracticeChunker(
        chunk_size=300,
        chunk_overlap=30,
        min_chunk_size=80,
    ).chunk(_document(markdown), _metadata())

    assert len(chunks) == 1
    assert chunks[0].metadata.heading_path == "第二章 > 2.1 电压测量"
    assert chunks[0].text.startswith("## 第二章")
    assert "### 2.1 电压测量" in chunks[0].text


def test_unbreakable_text_is_hard_cut() -> None:
    """没有任何分隔符的超长文本必须被硬切，不能突破长度上限或死循环。"""
    chunks = BestPracticeChunker(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=0,
    ).chunk(_document("## 1.1 安装\n\n" + "A" * 500), _metadata())

    assert len(chunks) > 1
    assert all(chunk.metadata.char_count <= 100 for chunk in chunks)


def test_page_mapping_from_offsets() -> None:
    """页码由切片起始偏移与页偏移表推导。"""
    page_one = "## 1.1 安装\n" + "甲" * 300 + "\n\n"
    page_two = "## 1.2 故障排查\n" + "乙" * 300
    document = _document(page_one + page_two, (0, len(page_one)))

    chunks = BestPracticeChunker(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=0,
    ).chunk(document, _metadata())

    assert {chunk.metadata.page_no for chunk in chunks} == {1, 2}
    second_page = [chunk for chunk in chunks if chunk.metadata.page_no == 2]
    assert any("乙" in chunk.text for chunk in second_page)


def test_table_section_type() -> None:
    """表格内容能被识别为 TABLE 版面类型。"""
    markdown = "| 型号 | 电压 | 电流 |\n| --- | --- | --- |\n| UT196 | 20V | 10A |"
    chunks = BestPracticeChunker().chunk(_document(markdown), _metadata())

    assert chunks[0].metadata.section_type is SectionType.TABLE
