"""手册适用型号与图谱锚点。

职责：从问题中确认手册的适用范围，保留该手册在图里的真实产品 ID。
在分层中的位置：领域层纯匹配逻辑，不连接存储或加载模型。
设计要点：共用手册的主文件名可能只写一种型号。文档目录决定范围，图节点
负责导航，二者不能互相替代。无法可靠定位时由编排层保留原有检索范围。
"""

import re
import unicodedata
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path


@dataclass(frozen=True)
class ProductScope:
    """同一轮各路召回共用的范围，避免图路径和向量查到不同手册。

    doc_ids 用于限制路径出处，product_ids 保留共用手册的真实图节点。
    expr 由存储根据可信文档 ID 编码，领域层只负责组合条件。
    """

    doc_ids: tuple[str, ...]
    product_ids: tuple[str, ...]
    expr: str

    def combine(self, expr: str | None) -> str:
        """与调用方的附加条件求交，防止其中的 or 绕过范围限制。

        Args:
            expr: 可选的存储过滤表达式。

        Returns:
            合并后的表达式。空条件直接沿用手册范围。

        Raises:
            无。表达式的语法由存储负责校验。
        """
        return f"({self.expr}) and ({expr})" if expr else self.expr


# 只有缺失结构化型号的旧文档才需要从名称推断型号。两位及以上数字可排除
# 常见的单字符故障码。操作系统和接口版本不能用来识别产品。
_CODE = re.compile(r"(?<![a-z0-9])[a-z]+[ -]?\d(?:[ -]?\d)+[a-z]*\+?")
_NON_PRODUCT = re.compile(r"^(?:windows|usb|hdmi|bluetooth|wifi|office|gen)\d")
_SEPARATOR = r"[\s‐‑–—-]"
_GAP = _SEPARATOR + "*"


def _normalize(value: str) -> str:
    """保留词边界，避免去空白后把相邻的两个英文词拼成一个型号。"""
    return unicodedata.normalize("NFKC", value).casefold()


def _mentions(
    question: str, model: str, *, series: bool = False, anchor: bool = False
) -> bool:
    """按完整型号匹配，允许省略空格或短横线，保留有区别意义的加号。"""
    key = re.sub(_SEPARATOR, "", model)
    if not key or _NON_PRODUCT.match(key):
        return False
    # 只对目录中的已知字符串放宽排版，用户输入从不作为正则执行。
    pattern = _GAP.join(map(re.escape, key))
    # 图节点有时由文件名派生，包含语言等附加信息。题面中的连字符后缀
    # 则可能区分两款设备，不能让基础型号误命中带后缀的变体。
    suffix = (
        r"(?![a-z0-9+]|-\d)"
        if anchor
        else r"(?![a-z0-9+]|[‐‑–—-][a-z0-9]|\s+[a-z](?![a-z0-9]))"
    )
    family = re.fullmatch(r"([a-z]+\d+)([a-z]*)(\+?)", key)
    if family:
        prefix, letters, plus = family.groups()
        # 手册可能用连续字母合写成员（例如 AB 表示 A、B 两款），普通的
        # 字母后缀不能任意拆分。只写系列基名时还需有明确的「系列」提示。
        stem = _GAP.join(prefix)
        if len(letters) > 1 and all(ord(b) == ord(a) + 1 for a, b in pairwise(letters)):
            member = rf"{stem}{_GAP}(?:[{letters}]|(?=系列)){re.escape(plus)}"
            pattern = f"(?:{pattern}|{member})"
        elif series and plus and not letters:
            # 只为明确标有「系列」的手册允许单字母子型号。独立型号中的
            # 加号是名称的一部分，不能据此推断出整套未声明的产品。
            pattern = rf"{stem}(?:{_GAP}[a-z])?{_GAP}\+"
    return bool(re.search(rf"(?<![a-z0-9]){pattern}{suffix}", question))


def matching_product_ids(
    question: str,
    models: tuple[str, ...],
    entity_ids: tuple[str, ...],
    file_name: str,
) -> tuple[str, ...] | None:
    """核对一份手册，匹配后找回包括合并前主型号在内的图谱锚点。

    Args:
        question: 用户问题，允许同时提及多款设备。
        models: 当前文档适用型号，包含共用手册的全部别名。
        entity_ids: 首块的实体 ID，可能混入部件或配件。
        file_name: 缺失型号元数据时用于补充识别的文件名。

    Returns:
        未匹配时为 None。匹配但没有可信产品节点时返回空元组，向量路仍可用。

    Raises:
        无。无法识别型号的手册不参与缩小范围。
    """
    products = {
        entity: _normalize(entity.removeprefix("Product:"))
        for entity in entity_ids
        if entity.startswith("Product:")
    }
    aliases = tuple(_normalize(model) for model in models if model.strip())
    if not aliases:
        aliases = tuple(
            code
            for value in (*products.values(), _normalize(Path(file_name).stem))
            for code in _CODE.findall(value)
        )
    normalized = _normalize(question)
    series = "系列" in file_name
    if not any(_mentions(normalized, alias, series=series) for alias in aliases):
        return None
    return tuple(
        entity
        for entity, name in products.items()
        if any(_mentions(name, alias, series=series, anchor=True) for alias in aliases)
    )
