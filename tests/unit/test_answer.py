"""答案引用校验的单元测试。

覆盖重点：`validate_citations` 是防幻觉的最后一道闸门。
LLM 可能生成上下文中不存在的引用编号，必须能在返回给用户前被捕获。
"""

from shopkeeper_brain.core.answer import Answer, Citation
from shopkeeper_brain.core.enums import AnswerStatus


def _citation(index: int, chunk_id: str = "doc_c0000") -> Citation:
    return Citation(
        index=index,
        chunk_id=chunk_id,
        file_name="用户指南.pdf",
        page_no=12,
        heading_path="第3章 > 3.2 硬件安装",
        snippet="松开底盖螺丝后插入内存条。",
    )


def test_matched_citations_pass_validation() -> None:
    """正文编号与引用列表一致时应无问题。"""
    answer = Answer(
        text="安装内存需要先断电 [1]，然后松开底盖 [2]。",
        citations=(_citation(1), _citation(2, "doc_c0001")),
    )
    assert answer.validate_citations() == []


def test_hallucinated_citation_is_detected() -> None:
    """正文引用了不存在的编号必须被发现。

    这是最常见的幻觉形态：模型见过太多「[3]」句式，
    上下文只有 2 条时仍可能写出 [3]。
    """
    answer = Answer(
        text="答案见 [1] 与 [3]。",
        citations=(_citation(1),),
    )
    problems = answer.validate_citations()
    assert any("不存在的编号" in problem for problem in problems)


def test_unused_citation_is_detected() -> None:
    """引用列表里有正文没用的编号，说明生成与引用拼装脱节。"""
    answer = Answer(
        text="答案见 [1]。",
        citations=(_citation(1), _citation(2, "doc_c0001")),
    )
    problems = answer.validate_citations()
    assert any("未被正文使用" in problem for problem in problems)


def test_duplicate_citation_index_is_detected() -> None:
    """重复编号会让用户无法判断到底引用了哪一条。"""
    answer = Answer(
        text="答案见 [1]。",
        citations=(_citation(1), _citation(1, "doc_c0001")),
    )
    problems = answer.validate_citations()
    assert any("重复" in problem for problem in problems)


def test_markdown_link_is_not_treated_as_citation() -> None:
    """Markdown 链接 `[文字](url)` 不应被误判为引用编号。

    只匹配纯数字方括号，避免把正文里的链接当成引用。
    """
    answer = Answer(
        text="详见 [官方文档](https://example.com) 与 [1]。",
        citations=(_citation(1),),
    )
    assert answer.validate_citations() == []


def test_refused_answer_flag() -> None:
    """拒答状态可被程序判定，使拒答率成为可统计指标。"""
    answer = Answer(text="当前资料中没有相关依据。", status=AnswerStatus.REFUSED)
    assert answer.is_refused
    assert not Answer(text="有依据的答案 [1]。", citations=(_citation(1),)).is_refused


def test_citation_label_contains_file_and_page() -> None:
    """引用标签必须同时给文件名与页码，用户才能定位到原文。"""
    label = _citation(1).as_label()
    assert "用户指南.pdf" in label
    assert "第 12 页" in label
