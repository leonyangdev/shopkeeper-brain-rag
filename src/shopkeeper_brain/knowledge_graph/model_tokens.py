"""型号与故障码的确定性识别规则。

职责：为索引期锚点与查询期实体链接提供同一套 token 识别逻辑。

在分层中的位置：能力层 knowledge_graph 内的纯逻辑模块，不依赖任何外部
服务。抽取器与实体链接器都引用它。

设计要点：
- **为什么识别规则必须只有一份**：索引期用一套规则把型号锚定成
  `Product:g540`，查询期若用另一套规则识别不出 `G540`，就会出现
  「图里有节点但永远召回不到」的静默故障。这类不一致单测很难覆盖，
  只能靠消除重复实现来避免。
- **为什么型号要求至少两位数字**：故障码 `E4` 只有一位数字，`Gen2`
  也只有一位。要求两位数字可以同时排除这两类误判，不需要维护一份
  庞大的例外表。
- **为什么保留停用词表**：`USB3.0`、`Windows11` 含两位以上数字，会通过
  数字规则。停用词表是最后一道过滤，只收文件名里高频出现的英文词。
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

# 通用代码 token：字母开头，允许数字、加号、点、下划线、连字符。
# 用于识别型号（G540 / UT105+ / B3-241H）。
_CODE_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9+._-]*)(?![A-Za-z0-9._-])"
)

# 故障码 token：1~2 位字母前缀 + 可选分隔符 + 数字 + 可选字母后缀。
# 限制前缀长度是为了排除 `USB3` 这类普通记号；`G540` 仍会匹配，
# 但它作为故障码的候选 ID 在图中不存在，不会产生路径。
_FAULT_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z]{1,2}[-_.]?\d{1,4}[A-Za-z]?)(?![A-Za-z0-9._-])"
)

# 文件名与问题中常见的非型号英文词。它们含数字时会被数字规则误判。
MODEL_STOPWORDS = frozenset(
    {
        "gen",
        "gen2",
        "windows",
        "windows10",
        "windows11",
        "office",
        "usb",
        "usb2",
        "usb3",
        "hdmi",
        "wifi",
        "bluetooth",
        "type",
        "type-c",
        "dc",
        "ac",
    }
)


def looks_like_model(token: str) -> bool:
    """判断 token 是否像产品型号。

    规则：至少含 2 个数字、长度不短于 3、不在停用词表内。
    """
    if len(token) < 3 or token.casefold() in MODEL_STOPWORDS:
        return False
    return sum(char.isdigit() for char in token) >= 2


def model_candidates(text: str) -> list[str]:
    """从文本中识别型号候选，保持出现顺序并去重。"""
    models: list[str] = []
    for match in _CODE_TOKEN.finditer(text):
        token = match.group(1).strip("-._")
        if not looks_like_model(token) or token in models:
            continue
        models.append(token)
    return models


def fault_candidates(text: str) -> list[str]:
    """从文本中识别故障码候选，保持出现顺序并去重。"""
    codes: list[str] = []
    for match in iter_fault_matches(text):
        code = match.group(1)
        if code not in codes:
            codes.append(code)
    return codes


def iter_fault_matches(text: str) -> list[re.Match[str]]:
    """返回全部故障码匹配及其位置。

    索引期锚点需要位置来判断「附近有没有故障关键词」，因此不能只返回
    字符串。查询期实体链接不需要位置，用 `fault_candidates` 即可。
    """
    return list(_FAULT_TOKEN.finditer(text))


def primary_model(file_name: str) -> str | None:
    """从文件名确定性地取主型号。

    只取第一个候选而不是取全部：一份合并文档可能覆盖多个型号，故障码
    只能落在一个作用域里。取第一个至少保证同一份文档每次索引结果一致。
    """
    for model in model_candidates(Path(file_name).stem):
        return model
    return None


def discover_document_model(file_name: str, head_text: str) -> str | None:
    """发现文档级主型号：文件名优先，文件名无型号时从正文首屏发现。

    为什么不能只靠文件名：「万用表的使用.pdf」这类文件名不含型号，但封面
    页明确写着型号（如 RS-12）。若只取文件名，整篇文档会丢失产品节点，
    型号锚点也无法挂到任何切片，图谱召回只能命中封面那一块。

    为什么只看正文首屏而不是全文：型号几乎总出现在封面/首页；全文扫描
    会把规格参数里的数字（220V、1999）误判成型号。调用方负责截取开头
    若干字传入，本函数不假设文本长度。

    Args:
        file_name: 文档文件名（含扩展名）。
        head_text: 文档开头的正文片段（封面/首页），用于兜底发现。

    Returns:
        主型号；文件名与首屏都没有时返回 None。
    """
    file_model = primary_model(file_name)
    if file_model:
        return file_model
    for model in model_candidates(head_text):
        return model
    return None


def compact(text: str) -> str:
    """归一化到「只用于子串比对」的形态：NFKC + 去空白 + casefold。"""
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(normalized.split()).casefold()
