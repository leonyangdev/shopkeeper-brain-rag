"""解析缓存的单元测试。

覆盖重点：
- 缓存必须完整保留逐页文本与页偏移，否则重建索引时页码会丢失。
- 缓存版本或内容损坏时必须安全失效（返回 None），让解析重跑而不是抛错。
"""

import json
from pathlib import Path

from shopkeeper_brain.core.document import ParsedDocument, ParsedPage
from shopkeeper_brain.core.enums import ParseMethod, ParseStatus
from shopkeeper_brain.parsing.parsed_cache import CACHE_VERSION, ParsedCache


def _document() -> ParsedDocument:
    """构造测试用解析产物。"""
    return ParsedDocument(
        file_name="扫描件.pdf",
        file_hash="a" * 64,
        pages=(
            ParsedPage(page_no=1, text="第一页文字"),
            ParsedPage(page_no=2, text="第二页文字"),
        ),
        markdown="# 标题\n第一页文字\n第二页文字\n",
        page_offsets=(0, len("# 标题\n第一页文字\n")),
        parse_method=ParseMethod.RAPIDOCR,
        parse_status=ParseStatus.PARTIAL,
        char_count=6,
    )


def test_cache_round_trip(tmp_path: Path) -> None:
    """写入后能原样读回。"""
    cache = ParsedCache(tmp_path)
    original = _document()
    cache.save(original, "rapidocr", 200)

    loaded = cache.load("a" * 64, "rapidocr", 200)

    assert loaded is not None
    assert loaded.markdown == original.markdown
    assert loaded.page_offsets == original.page_offsets
    assert [(page.page_no, page.text) for page in loaded.pages] == [
        (1, "第一页文字"),
        (2, "第二页文字"),
    ]
    assert loaded.parse_method is ParseMethod.RAPIDOCR
    assert loaded.parse_status is ParseStatus.PARTIAL


def test_missing_cache_returns_none(tmp_path: Path) -> None:
    """未命中返回 None。"""
    assert ParsedCache(tmp_path).load("b" * 64, "rapidocr", 200) is None


def test_version_mismatch_invalidates_cache(tmp_path: Path) -> None:
    """版本不符视为未命中。"""
    cache = ParsedCache(tmp_path)
    cache.save(_document(), "rapidocr", 200)
    path = tmp_path / f"{'a' * 64}.rapidocr.dpi200.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["cache_version"] = CACHE_VERSION + 1
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    assert cache.load("a" * 64, "rapidocr", 200) is None


def test_corrupted_cache_returns_none(tmp_path: Path) -> None:
    """损坏的缓存不能让索引失败。"""
    cache = ParsedCache(tmp_path)
    path = tmp_path / f"{'a' * 64}.rapidocr.dpi200.json"
    path.write_text("{not-json", encoding="utf-8")

    assert cache.load("a" * 64, "rapidocr", 200) is None


def test_write_markdown_sanitizes_file_name(tmp_path: Path) -> None:
    """文件名中的非法字符要被替换，避免写入失败。"""
    cache = ParsedCache(tmp_path)
    document = ParsedDocument(
        file_name="a:b?c*.pdf",
        file_hash="c" * 64,
        pages=(ParsedPage(page_no=1, text="内容"),),
        markdown="内容",
        page_offsets=(0,),
        parse_method=ParseMethod.PYMUPDF,
        char_count=2,
    )

    path = cache.write_markdown(document)

    assert path.is_file()
    assert path.name == "a_b_c_.md"
