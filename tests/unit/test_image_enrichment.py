"""图片增强编排的单测。

覆盖重点：
- 图片占位行被替换成「标题 + 描述 + MinIO URL」；
- 替换后 page_offsets 精确平移，chunk 页码不会错位；
- 小图标被跳过并从 Markdown 移除；
- 上传失败时保留原始引用，不中断整份文档。
"""

from pathlib import Path

from PIL import Image as PillowImage

from shopkeeper_brain.core.document import ParsedDocument, ParsedImage, ParsedPage
from shopkeeper_brain.core.enums import ParseMethod, ParseStatus
from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.image_processing.base import BaseImageDescriber, ImageDescription
from shopkeeper_brain.pipeline.image_enrichment import ImageEnricher
from shopkeeper_brain.storage.object_base import BaseObjectStore


class _FakeDescriber(BaseImageDescriber):
    """固定返回图片描述。"""

    def describe(self, image_path: Path) -> ImageDescription:
        return ImageDescription(
            title="设备接口示意图", description="展示电源与网口位置"
        )


class _FakeObjectStore(BaseObjectStore):
    """内存对象存储，返回固定前缀 URL。"""

    def __init__(self, *, fail: bool = False) -> None:
        self.uploaded: list[str] = []
        self._fail = fail

    def ensure_bucket(self) -> None:
        return None

    def upload_image(self, local_path: Path, object_key: str) -> str:
        if self._fail:
            raise ShopkeeperBrainError("upload failed")
        self.uploaded.append(object_key)
        return f"http://minio.local/shopkeeper-images/{object_key}"

    def build_url(self, object_key: str) -> str:
        return f"http://minio.local/shopkeeper-images/{object_key}"


def _write_image(path: Path, width: int, height: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    PillowImage.new("RGB", (width, height), (200, 200, 200)).save(path, "JPEG")
    return path


def _document(
    image_path: Path, markdown: str, page_offsets: tuple[int, ...]
) -> ParsedDocument:
    image_id = "p001_i001"
    return ParsedDocument(
        file_name="手册.pdf",
        file_hash="hash",
        pages=(
            ParsedPage(page_no=1, text="正文"),
            ParsedPage(page_no=2, text="第二页"),
        ),
        markdown=markdown,
        page_offsets=page_offsets,
        parse_method=ParseMethod.MINERU,
        parse_status=ParseStatus.SUCCESS,
        char_count=10,
        images=(
            ParsedImage(
                image_id=image_id,
                page_no=1,
                markdown_ref="images/a.jpg",
                file_path=str(image_path),
                bbox=(0.1, 0.1, 0.4, 0.4),
            ),
        ),
    )


def test_enrich_replaces_placeholder_and_adjusts_page_offsets(tmp_path: Path) -> None:
    image = _write_image(tmp_path / "images" / "a.jpg", 320, 200)
    second_page = "# 标题\n正文\n![p001_i001](images/a.jpg)\n"
    document = _document(image, second_page + "第二页内容\n", (0, len(second_page)))

    enricher = ImageEnricher(_FakeDescriber(), _FakeObjectStore())
    enriched, stats = enricher.enrich(document, doc_id="doc-1")

    assert (
        "![设备接口示意图](http://minio.local/shopkeeper-images/doc-1/p001_i001.jpg)"
        in (enriched.markdown)
    )
    assert "> 图片说明：展示电源与网口位置" in enriched.markdown
    assert stats.described == 1
    # 第二页的整体后移量必须等于替换前后的长度差。
    old_line = "![p001_i001](images/a.jpg)"
    new_block = (
        "![设备接口示意图](http://minio.local/shopkeeper-images/doc-1/p001_i001.jpg)\n"
        "> 图片说明：展示电源与网口位置"
    )
    assert enriched.page_offsets[1] == document.page_offsets[1] + len(new_block) - len(
        old_line
    )


def test_enrich_skips_small_images(tmp_path: Path) -> None:
    image = _write_image(tmp_path / "images" / "small.jpg", 40, 40)
    document = _document(image, "正文\n![p001_i001](images/a.jpg)\n", (0,))

    enricher = ImageEnricher(
        _FakeDescriber(), _FakeObjectStore(), min_width=80, min_height=80
    )
    enriched, stats = enricher.enrich(document, doc_id="doc-1")

    assert stats.skipped == 1
    assert "images/a.jpg" not in enriched.markdown


def test_enrich_keeps_original_when_upload_fails(tmp_path: Path) -> None:
    image = _write_image(tmp_path / "images" / "a.jpg", 320, 200)
    document = _document(image, "![p001_i001](images/a.jpg)\n", (0,))

    enricher = ImageEnricher(_FakeDescriber(), _FakeObjectStore(fail=True))
    enriched, stats = enricher.enrich(document, doc_id="doc-1")

    assert stats.failed == 1
    assert enriched.markdown == document.markdown
