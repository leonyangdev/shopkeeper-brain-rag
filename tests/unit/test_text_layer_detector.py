"""文字层探测器的单元测试。

覆盖重点：
- 有文字层的 PDF 必须判定为可走 PyMuPDF 路径。
- 纯图片/空白页必须判定为扫描件，触发 OCR。
- 阈值可注入，保证边界行为可测且与文档 ID 算法口径一致。
"""

from pathlib import Path

import pymupdf

from shopkeeper_brain.parsing.text_layer_detector import TextLayerDetector


def _create_pdf(path: Path, page_texts: list[str]) -> None:
    """生成测试 PDF。

    Args:
        path: 输出路径。
        page_texts: 每页文字，空字符串表示空白页。
    """
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=12)
    document.save(path)
    document.close()


def test_detects_text_layer(tmp_path: Path) -> None:
    """有足够文字时判定为有文字层。"""
    pdf = tmp_path / "text.pdf"
    _create_pdf(pdf, ["这是一段可以提取的文字。" * 10])

    report = TextLayerDetector().inspect(pdf)

    assert report.has_text_layer is True
    assert report.page_count == 1
    assert report.char_count >= 100
    assert report.empty_page_numbers == ()


def test_detects_scanned_document(tmp_path: Path) -> None:
    """没有任何文字时判定为扫描件。"""
    pdf = tmp_path / "blank.pdf"
    _create_pdf(pdf, ["", ""])

    report = TextLayerDetector().inspect(pdf)

    assert report.has_text_layer is False
    assert report.char_count == 0
    assert report.empty_page_numbers == (1, 2)


def test_threshold_is_configurable(tmp_path: Path) -> None:
    """阈值可注入，用于覆盖临界场景。"""
    pdf = tmp_path / "short.pdf"
    _create_pdf(pdf, ["短文本"])

    assert TextLayerDetector(char_threshold=100).inspect(pdf).has_text_layer is False
    assert TextLayerDetector(char_threshold=2).inspect(pdf).has_text_layer is True


def test_flags_pages_without_text(tmp_path: Path) -> None:
    """整体有文字但个别页为空白时，空白页要被标记出来。"""
    pdf = tmp_path / "partial.pdf"
    _create_pdf(pdf, ["有文字的一页" * 30, ""])

    report = TextLayerDetector().inspect(pdf)

    assert report.has_text_layer is True
    assert report.empty_page_numbers == (2,)
