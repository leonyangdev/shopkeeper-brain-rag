"""重复文档元数据合并的单元测试。

覆盖重点：同内容文档合并后，型号必须取并集 —— 这是「G540 怎么加内存」
这类问题能在共用手册里被检索到的前提。
"""

from shopkeeper_brain.parsing.metadata_extractor import FileMetadata
from shopkeeper_brain.pipeline.indexing import merge_file_metadata


def test_models_are_unioned_in_order() -> None:
    """型号取并集并保持出现顺序。"""
    merged = merge_file_metadata(
        [
            FileMetadata(brand="华为", product_models=("G540",), doc_version="v1"),
            FileMetadata(
                brand="华为", product_models=("S520 Gen2", "S540"), doc_version="v1"
            ),
        ]
    )
    assert merged.product_models == ("G540", "S520 Gen2", "S540")
    assert merged.doc_version == "v1"


def test_versions_are_deduplicated_and_joined() -> None:
    """版本号去重后保留不同值。"""
    merged = merge_file_metadata(
        [
            FileMetadata(doc_version="Windows11_03"),
            FileMetadata(doc_version="Windows11_03"),
            FileMetadata(doc_version="KOS_05"),
        ]
    )
    assert merged.doc_version == "Windows11_03|KOS_05"


def test_first_non_empty_scalar_wins() -> None:
    """标量字段取第一个非空值。"""
    merged = merge_file_metadata(
        [
            FileMetadata(brand="", product_line=""),
            FileMetadata(brand="华为", product_line="擎云", category="pc"),
        ]
    )
    assert merged.brand == "华为"
    assert merged.product_line == "擎云"
    assert merged.category == "pc"
