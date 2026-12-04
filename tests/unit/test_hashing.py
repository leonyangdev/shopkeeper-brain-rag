"""哈希与文档 ID 算法的单元测试。

覆盖重点：
- 内容哈希必须忽略空白差异（否则同一内容会被判成不同文档）。
- 扫描件必须走文件字节分支而非内容分支（否则多份扫描件会被合并）。
- 文档 ID 必须能复现评测集的 expected_doc_ids —— 这是阶段 2 评测成立的前提。
"""

import json
from pathlib import Path

import pytest

from shopkeeper_brain.utils.hashing import (
    SCANNED_DOCUMENT_CHAR_THRESHOLD,
    content_hash,
    evaluation_source_doc_id,
    file_hash,
    looks_scanned,
    total_stripped_chars,
)

RAW_DOCS_DIR = Path("data/raw")
EVAL_SET_PATH = Path("data/eval/dataset_v1.jsonl")


def test_file_hash_is_stable_for_same_bytes() -> None:
    """相同字节必须得到相同哈希。去重逻辑完全依赖这个性质。"""
    assert file_hash(b"%PDF-1.7 content") == file_hash(b"%PDF-1.7 content")


def test_file_hash_differs_for_different_bytes() -> None:
    """字节不同则哈希不同，否则不同文档会被误判为重复。"""
    assert file_hash(b"a") != file_hash(b"b")


def test_content_hash_ignores_whitespace() -> None:
    """空白差异不应影响内容哈希。

    PDF 提取出的文本会带排版换行；若哈希包含空白，
    同一段文字在不同解析结果下会被判成不同内容，增量更新逻辑会反复重灌。
    """
    assert content_hash(["内存 条 安装"]) == content_hash(["内存条安装"])
    assert content_hash(["第一页\n", "第二页"]) == content_hash(["第一页第二页"])


def test_content_hash_ignores_page_boundaries() -> None:
    """分页位置不同但文字相同，应视为同一内容。

    同一手册的不同型号版本常常只差分页，内容完全一致。
    """
    assert content_hash(["AB", "CD"]) == content_hash(["ABC", "D"])


def test_content_hash_changes_when_text_changes() -> None:
    """文字变化必须反映到哈希上，否则增量更新会漏掉真实修改。"""
    assert content_hash(["量程 20V"]) != content_hash(["量程 200V"])


def test_total_stripped_chars_counts_per_page_stripped_length() -> None:
    """字符统计口径为「各页去首尾空白后的长度之和」。

    注意页内空白仍计入。这个口径与评测集生成时一致，改动会导致 ID 失配。
    """
    assert total_stripped_chars(["  ab  ", " c d "]) == 2 + 3


def test_looks_scanned_respects_threshold() -> None:
    """低于阈值判为扫描件，达到阈值判为有文字层。"""
    assert looks_scanned([""])
    assert looks_scanned(["x" * (SCANNED_DOCUMENT_CHAR_THRESHOLD - 1)])
    assert not looks_scanned(["x" * SCANNED_DOCUMENT_CHAR_THRESHOLD])


def test_evaluation_source_doc_id_same_text_different_bytes_share_id() -> None:
    """有文字层时按内容分组：文本相同、字节不同，ID 必须相同。

    这是「一份手册多型号」能被正确合并的机制。
    """
    pages = ["同一份用户指南内容" * 20]
    first = evaluation_source_doc_id(b"%PDF version-A", pages)
    second = evaluation_source_doc_id(b"%PDF version-B-different", pages)
    assert first == second


def test_evaluation_source_doc_id_scanned_documents_stay_distinct() -> None:
    """扫描件按字节分组：空文本但字节不同，ID 必须不同。

    若这里退化成相同 ID，多份互不相关的扫描件会被合并成一份文档，
    评测集中的多个 doc_id 也会塌缩成一个。
    """
    first = evaluation_source_doc_id(b"%PDF scan-1", [""])
    second = evaluation_source_doc_id(b"%PDF scan-2", [""])
    assert first != second


def test_evaluation_source_doc_id_is_uuid5() -> None:
    """ID 必须是合法的 UUID v5，与评测集格式一致。"""
    import uuid

    value = evaluation_source_doc_id(b"%PDF x", ["内容" * 100])
    assert uuid.UUID(value).version == 5


@pytest.mark.integration
def test_evaluation_source_doc_id_reproduces_eval_dataset() -> None:
    """复现评测集的全部 expected_doc_ids。

    这是整个评测体系的地基：ID 不一致时，Recall / MRR 全部失去意义。
    失败时先检查两点 —— PyMuPDF 是否用了 `sort=False`、
    扫描件阈值是否仍是 100。
    """
    if not RAW_DOCS_DIR.is_dir() or not EVAL_SET_PATH.is_file():
        pytest.skip("缺少语料或评测集，跳过复现校验")

    import pymupdf

    expected: dict[str, str] = {}
    with EVAL_SET_PATH.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                for evidence in row.get("expected_evidence", []):
                    expected[evidence["file_name"]] = evidence["document_id"]

    pdf_paths = sorted(RAW_DOCS_DIR.glob("*.pdf"))
    assert pdf_paths, "语料目录为空，无法校验"

    mismatched: list[str] = []
    for pdf_path in pdf_paths:
        wanted = expected.get(pdf_path.name)
        if wanted is None:
            continue
        with pymupdf.open(pdf_path) as document:
            pages = [page.get_text(sort=False) for page in document]
        actual = evaluation_source_doc_id(pdf_path.read_bytes(), pages)
        if actual != wanted:
            mismatched.append(f"{pdf_path.name}: {actual} != {wanted}")

    assert not mismatched, "以下文件的 ID 无法复现:\n" + "\n".join(mismatched)
