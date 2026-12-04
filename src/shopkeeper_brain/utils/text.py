"""文本规范化工具。

职责：提供与哈希、比对、切片共用的文本处理函数。

在分层中的位置：基础层 utils/。不依赖任何业务模块。

设计要点：
- `strip_all_whitespace` 刻意去掉**全部**空白而不仅是首尾空白。
  原因是 PDF 提取出的文本会因排版差异带上换行、全角空格、制表符，
  同一段文字在不同解析器下空白分布可能不同。若哈希包含空白，
  同一份内容会被判成不同文档。去空白后比对才能对齐「内容是否相同」这个语义。
"""

import re

# 匹配所有 Unicode 空白字符，含全角空格 \u3000。
# 不用 `str.split()` 直接拼接是因为它按「空白串」切分，语义等价但可读性差；
# 这里保留正则是为了让「去掉哪些字符」显式可查。
_WHITESPACE_PATTERN = re.compile(r"\s+", flags=re.UNICODE)

# token 估算：一个汉字算一个 token，连续的英文/数字串算一个 token。
# 这是为元数据统计与成本预估服务的粗估，不用于模型输入截断 ——
# 模型侧必须用真正的 tokenizer，粗估会把「G540」和「内」都算成一个 token。
_TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+")


def strip_all_whitespace(text: str) -> str:
    """去掉文本中的全部空白字符。

    用于生成内容哈希。注意这意味着「A B」与「AB」会被视为同一内容 ——
    对本项目是期望行为：中文文档里空白多为排版产物，不代表语义差异。

    Args:
        text: 原始文本。

    Returns:
        不含任何空白字符的文本。
    """
    return _WHITESPACE_PATTERN.sub("", text)


def collapse_whitespace(text: str) -> str:
    """把连续空白压成单个空格并去掉首尾空白。

    用于要展示给用户的文本（引用片段、日志），保持可读性。
    与 `strip_all_whitespace` 的区别：这个保留词间空格，不破坏英文单词边界。

    Args:
        text: 原始文本。

    Returns:
        空白已归一化的文本。
    """
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def truncate(text: str, max_chars: int, suffix: str = "…") -> str:
    """按字符数截断文本，超出部分用省略号代替。

    用于日志与引用片段展示。按字符而非 token 截断，因为这里不需要精确
    控制模型上下文，只需要控制展示宽度。

    Args:
        text: 原始文本。
        max_chars: 保留的最大字符数，必须为正。
        suffix: 截断后追加的标记。

    Returns:
        截断后的文本；未超出时原样返回。
    """
    if max_chars <= 0:
        raise ValueError(f"max_chars 必须为正数，实际收到 {max_chars}")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + suffix


def estimate_token_count(text: str) -> int:
    """粗略估算文本的 token 数。

    中文按字计、英文按词计。用途仅限于元数据统计与成本预估 ——
    真实 token 数由模型 tokenizer 决定，两者会存在偏差。

    Args:
        text: 原始文本。

    Returns:
        估算的 token 数。
    """
    return len(_TOKEN_PATTERN.findall(text))
