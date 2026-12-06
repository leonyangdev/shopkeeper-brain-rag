"""原始 PDF 定位的单元测试。

在线阅读依赖「doc_id → 原始文件」这条反查链路：文件名白名单、目录优先级
与缺失时的错误码都必须确定，否则前端只能看到一个空白 iframe。
"""

import pytest

from shopkeeper_brain.api.document_service import DocumentService
from shopkeeper_brain.api.errors import ApiError
from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.storage.base import DocumentRecord


class FakeStore:
    """只实现文档列表聚合用到的存储方法。"""

    def __init__(self, file_names: tuple[str, ...] = ("manual.pdf",)) -> None:
        self._file_names = file_names

    def list_documents(self) -> list[DocumentRecord]:
        if not self._file_names:
            return []
        return [
            DocumentRecord(
                doc_id="doc-1",
                file_names=self._file_names,
                product_models=("W515X",),
                chunk_count=42,
            )
        ]


def build_service(tmp_path, file_names: tuple[str, ...] = ("manual.pdf",)):
    """构造只用于定位原始文件的服务。

    解析器与索引流水线在 `resolve_source_path` 里完全用不到，传 None 只是
    为了不把重模型拉进这个纯路径逻辑的测试。
    """
    settings = get_settings().model_copy(
        update={
            "upload_dir": tmp_path / "uploads",
            "raw_docs_dir": tmp_path / "raw",
        }
    )
    return DocumentService(
        settings=settings,
        parser=None,
        indexing_pipeline=None,
        store=FakeStore(file_names),
    )


def test_resolve_source_path_prefers_upload_dir(tmp_path) -> None:
    """同名文件同时存在时，上传目录优先：那是使用者明确要求入库的版本。"""
    uploads = tmp_path / "uploads" / "digest"
    uploads.mkdir(parents=True)
    (uploads / "manual.pdf").write_bytes(b"%PDF upload")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "manual.pdf").write_bytes(b"%PDF raw")

    path, file_name = build_service(tmp_path).resolve_source_path("doc-1")

    assert path.read_bytes() == b"%PDF upload"
    assert file_name == "manual.pdf"


def test_resolve_source_path_falls_back_to_raw_dir(tmp_path) -> None:
    """语料目录里的原始文档同样可以在线阅读。"""
    raw = tmp_path / "raw" / "nested"
    raw.mkdir(parents=True)
    (raw / "manual.pdf").write_bytes(b"%PDF raw")

    path, _ = build_service(tmp_path).resolve_source_path("doc-1")

    assert path.parent == raw


def test_resolve_source_path_raises_when_file_missing(tmp_path) -> None:
    """原始文件被移动或删除时必须明确报 404，而不是返回任意路径。"""
    service = build_service(tmp_path)

    with pytest.raises(ApiError) as error:
        service.resolve_source_path("doc-1")

    assert error.value.status_code == 404
    assert error.value.code == "SOURCE_NOT_FOUND"


def test_resolve_source_path_raises_for_unknown_document(tmp_path) -> None:
    """向量库里没有的文档不允许反查文件。"""
    service = build_service(tmp_path, file_names=())

    with pytest.raises(ApiError) as error:
        service.resolve_source_path("doc-1")

    assert error.value.status_code == 404
    assert error.value.code == "DOCUMENT_NOT_FOUND"
