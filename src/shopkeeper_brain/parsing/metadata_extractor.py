"""从文件名提取文档业务元数据。

职责：根据文件名推断品牌、产品线、型号、品类、文档类型、语言与版本号。

在分层中的位置：能力层 parsing 的辅助模块，由索引流水线调用。

设计要点：
- **为什么从文件名提取而不是解析文档正文**：厂商手册的封面与页眉格式各异，
  正文提取型号的召回率不稳定；而文件名是企业文档管理中最规范的部分，
  规则明确、可测试、可解释。语料只有 45 份，规则覆盖成本远低于训练或
  调 LLM 抽取。
- **为什么 `product_models` 是元组**：语料里有 6 组「同一内容、多个型号」的
  文档（如 G540 / S520 Gen2 / S540）。解析单份时可能就有多个型号
  （`UT105+ ；UT107+`），合并重复文档时还要做并集。单值字段无法表达。
- **规则顺序有意义**：品牌与产品线先判定，型号再按品牌分支提取。若先跑
  「UT 系列」再跑「华为」规则，`华为擎云` 不会被误伤；但反过来也不会，
  因为各分支正则互斥。保持顺序是为了让新增规则时容易判断插入位置。
"""

import re
from dataclasses import dataclass
from pathlib import Path

# 型号里允许的字符：字母数字、加号（UT105+）、连字符（B3-241H）、点（少见）。
_MODEL_CHARS = r"[A-Za-z0-9][A-Za-z0-9+._-]*"

# 华为擎云型号：G540 / L420x / W515y / S520 Gen2 / B530
_QINGYUN_MODEL_PATTERN = re.compile(
    r"华为擎云\s*([A-Za-z]\d+[A-Za-z0-9]*(?:\s*Gen\s*\d+)?)"
)
# HUAWEI MateBook / MateStation 型号：B5-440 / B515 / S
_MATE_MODEL_PATTERN = re.compile(
    rf"HUAWEI\s+Mate(?:Book|Station)\s+({_MODEL_CHARS})",
    flags=re.IGNORECASE,
)
# 华为显示器型号：B3-241H
_MONITOR_MODEL_PATTERN = re.compile(rf"华为显示器\s*({_MODEL_CHARS})")
# Aolynk 网桥型号：CB304n
_AOLYNK_MODEL_PATTERN = re.compile(rf"Aolynk\s+({_MODEL_CHARS})")
# H3C 网关型号：LA2608。型号后可能直接跟中文（LA2608室内无线网关），
# 因此不允许正则贪婪吞掉中文。
_H3C_MODEL_PATTERN = re.compile(r"H3C\s+([A-Za-z]+\d+[A-Za-z0-9]*)")
# hak180 只有一个型号，文件名里直接出现。
_HAK_MODEL_PATTERN = re.compile(r"(hak\d+)", flags=re.IGNORECASE)
# 优利德 UT 系列：UT105+ / UT107+ / UT71ABCDE / UT33+ / UT39E+
_UT_MODEL_PATTERN = re.compile(r"UT\d+[A-Za-z]*(?:\+)?")

# 文件名末尾的括号参数，如 `(YTFZ,Windows11_03,zh-cn)`。
_PARENTHESIS_PATTERN = re.compile(r"[（(]([^）)]*)[）)]")

# 型号短于该长度时，把它与产品线拼在一起，避免只留下一个字母。
# 例：`HUAWEI MateStation S` 的型号是 `S`，单独看毫无区分度。
_SHORT_MODEL_LENGTH = 2


@dataclass(frozen=True)
class FileMetadata:
    """从单个文件名推断出的业务元数据。

    字段含义与 `DocumentMetadata` 中同名业务字段一致。
    """

    brand: str = ""
    product_line: str = ""
    product_models: tuple[str, ...] = ()
    category: str = ""
    doc_type: str = "user_manual"
    language: str = "zh-cn"
    doc_version: str = ""


def extract_file_metadata(file_name: str) -> FileMetadata:
    """从文件名提取业务元数据。

    Args:
        file_name: 文件名（可含扩展名）。

    Returns:
        提取结果。无法判断的字段留空，不做猜测 —— 猜错型号比留空更糟，
        因为错误的元数据会直接导致按型号过滤时召回错误文档。
    """
    stem = Path(file_name).stem

    brand = _detect_brand(stem)
    product_line = _detect_product_line(stem)
    category = _detect_category(product_line)
    models = _detect_models(stem, brand=brand, product_line=product_line)

    return FileMetadata(
        brand=brand,
        product_line=product_line,
        product_models=models,
        category=category,
        doc_type=_detect_doc_type(stem),
        language=_detect_language(stem),
        doc_version=_detect_doc_version(stem),
    )


def _detect_brand(stem: str) -> str:
    """判定品牌。"""
    if "华为" in stem or "HUAWEI" in stem.upper():
        return "华为"
    if "H3C" in stem.upper():
        return "H3C"
    if "Aolynk" in stem:
        return "Aolynk"
    if "迅饶" in stem:
        return "迅饶"
    if "hak" in stem.lower():
        return "hak180"
    if "UT" in stem or "优利德" in stem or "UNI-T" in stem.upper():
        return "优利德"
    return ""


def _detect_product_line(stem: str) -> str:
    """判定产品线。"""
    if "擎云" in stem:
        return "擎云"
    if "MateBook" in stem or "Matebook" in stem:
        return "MateBook"
    if "MateStation" in stem or "Matestation" in stem:
        return "MateStation"
    if "显示器" in stem:
        return "显示器"
    if "网桥" in stem or "网关" in stem:
        return "网关"
    if "万用表" in stem or "仪器" in stem or "UT" in stem or "hak" in stem.lower():
        return "仪器"
    return ""


def _detect_category(product_line: str) -> str:
    """把产品线映射为品类。"""
    mapping = {
        "擎云": "pc",
        "MateBook": "pc",
        "MateStation": "pc",
        "显示器": "monitor",
        "网关": "gateway",
        "仪器": "instrument",
    }
    return mapping.get(product_line, "")


def _detect_doc_type(stem: str) -> str:
    """判定文档类型。"""
    if "安全手册" in stem:
        return "safety_manual"
    if "配置说明" in stem or "通讯配置" in stem:
        return "config_guide"
    return "user_manual"


def _detect_language(stem: str) -> str:
    """判定语言。语料只有中英文两种。"""
    if "英文" in stem:
        return "en"
    # 少数英文说明书的文件名用 `-en` / `_en` 结尾（如 UT71ABCDE-cn-sms 是中文）。
    if re.search(r"(?:^|[-_])en(?:$|[-_])", stem, flags=re.IGNORECASE):
        return "en"
    return "zh-cn"


def _detect_doc_version(stem: str) -> str:
    """从文件名括号中提取版本号。

    括号内容形如 `型号代码,平台_版本,语言`。型号代码对定位文档无意义，
    语言与 `language` 字段重复，因此取中间部分作为版本。
    """
    match = _PARENTHESIS_PATTERN.search(stem)
    if not match:
        return ""
    parts = [part.strip() for part in match.group(1).split(",")]
    if len(parts) >= 3:
        return ",".join(parts[1:-1])
    if len(parts) == 2:
        return parts[0]
    return ""


def _detect_models(stem: str, *, brand: str, product_line: str) -> tuple[str, ...]:
    """按品牌分支提取型号。

    Args:
        stem: 去除扩展名的文件名。
        brand: 已判定品牌。
        product_line: 已判定产品线。

    Returns:
        去重后的型号元组，保持出现顺序。
    """
    models: list[str] = []

    if product_line == "擎云":
        models.extend(
            match.group(1).strip() for match in _QINGYUN_MODEL_PATTERN.finditer(stem)
        )
    elif product_line in {"MateBook", "MateStation"}:
        for match in _MATE_MODEL_PATTERN.finditer(stem):
            model = match.group(1).strip()
            if len(model) <= _SHORT_MODEL_LENGTH:
                # `MateStation S` 的型号只有一个字母，必须带上产品线才有意义。
                model = f"{product_line} {model}"
            models.append(model)
    elif product_line == "显示器":
        models.extend(match.group(1) for match in _MONITOR_MODEL_PATTERN.finditer(stem))

    if brand == "Aolynk":
        models.extend(match.group(1) for match in _AOLYNK_MODEL_PATTERN.finditer(stem))
    if brand == "H3C":
        models.extend(match.group(1) for match in _H3C_MODEL_PATTERN.finditer(stem))
    if brand == "hak180":
        models.extend(match.group(1) for match in _HAK_MODEL_PATTERN.finditer(stem))
    if brand == "优利德":
        models.extend(_UT_MODEL_PATTERN.findall(stem))

    # 去重但保留顺序：同一文件名里型号可能重复出现（封面与页眉各一次）。
    unique: list[str] = []
    for model in models:
        cleaned = model.strip().strip("-_")
        if cleaned and cleaned not in unique:
            unique.append(cleaned)
    return tuple(unique)
