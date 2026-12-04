"""文件名元数据提取的单元测试。

覆盖重点：
- 6 组「同内容多型号」文档的型号必须被正确提取，否则合并后无法按型号召回。
- UT 系列一份文件里出现多个型号（UT105+ / UT107+）时必须全部保留。
- 版本号、语言、文档类型的规则必须稳定，避免重建索引后元数据漂移。
"""

from shopkeeper_brain.parsing.metadata_extractor import extract_file_metadata


def test_extracts_qingyun_model_and_version() -> None:
    """擎云系列：型号 + 括号中的平台版本。"""
    metadata = extract_file_metadata(
        "华为擎云 G540 用户指南-(YTFZ,Windows11_03,zh-cn).pdf"
    )
    assert metadata.brand == "华为"
    assert metadata.product_line == "擎云"
    assert metadata.product_models == ("G540",)
    assert metadata.category == "pc"
    assert metadata.doc_version == "Windows11_03"
    assert metadata.language == "zh-cn"


def test_extracts_gen_suffix_model() -> None:
    """`S520 Gen2` 的 Gen 后缀属于型号的一部分，不能被截断。"""
    metadata = extract_file_metadata(
        "华为擎云 S520 Gen2 用户指南-(YTGZ,Windows11_03,zh-cn).pdf"
    )
    assert metadata.product_models == ("S520 Gen2",)


def test_extracts_matebook_hyphenated_model() -> None:
    """MateBook 型号带连字符。"""
    metadata = extract_file_metadata(
        "HUAWEI MateBook B5-440 用户指南-(KLVFZ,Windows11_02,zh-cn).pdf"
    )
    assert metadata.brand == "华为"
    assert metadata.product_line == "MateBook"
    assert metadata.product_models == ("B5-440",)


def test_short_matestation_model_keeps_product_line() -> None:
    """单字母型号必须带上产品线，否则 `S` 毫无区分度。"""
    metadata = extract_file_metadata(
        "HUAWEI MateStation S 12代酷睿版 用户指南-(PUC,Windows11_02,zh-cn).pdf"
    )
    assert metadata.product_models == ("MateStation S",)


def test_extracts_monitor_model() -> None:
    """显示器型号。"""
    metadata = extract_file_metadata(
        "华为显示器 B3-241H 用户指南-(SSN-24BZ,VGA,04,zh-cn).pdf"
    )
    assert metadata.product_line == "显示器"
    assert metadata.category == "monitor"
    assert metadata.product_models == ("B3-241H",)
    # 括号中间有两段：平台与版本，必须都保留。
    assert metadata.doc_version == "VGA,04"


def test_extracts_multiple_ut_models() -> None:
    """一份说明书覆盖两个型号时，两个都必须保留。"""
    metadata = extract_file_metadata("UT105+ ；UT107+中文说明书.pdf")
    assert metadata.brand == "优利德"
    assert metadata.category == "instrument"
    assert metadata.product_models == ("UT105+", "UT107+")


def test_extracts_english_language() -> None:
    """含「英文」的说明书语言为 en。"""
    metadata = extract_file_metadata("UT89XE英文说明书.pdf")
    assert metadata.language == "en"
    assert metadata.product_models == ("UT89XE",)


def test_extracts_gateway_brands() -> None:
    """网关文档的品牌与型号。"""
    aolynk = extract_file_metadata(
        "Aolynk CB304n Cable网桥 用户手册-5W100-整本手册.pdf"
    )
    assert (aolynk.brand, aolynk.product_line, aolynk.category) == (
        "Aolynk",
        "网关",
        "gateway",
    )
    assert aolynk.product_models == ("CB304n",)

    h3c = extract_file_metadata("H3C LA2608室内无线网关 用户手册-6W100-整本手册.pdf")
    assert (h3c.brand, h3c.product_models) == ("H3C", ("LA2608",))


def test_detects_safety_manual_type() -> None:
    """安全手册的文档类型必须区分出来。"""
    metadata = extract_file_metadata("hak180产品安全手册.pdf")
    assert metadata.doc_type == "safety_manual"
    assert metadata.product_models == ("hak180",)


def test_unknown_document_keeps_models_empty() -> None:
    """无法判断型号时留空，不猜测。"""
    metadata = extract_file_metadata("万用表的使用.pdf")
    assert metadata.product_models == ()
    assert metadata.category == "instrument"
