"""哈希与文档标识生成。

职责：提供文件哈希、内容哈希，以及与评测集一致的文档 ID 生成算法。

在分层中的位置：基础层 utils/。纯函数，不依赖配置与外部服务。

设计要点：
- **为什么哈希要分两种**：
  `file_hash` 是 PDF 字节哈希，回答「这是不是同一个文件」；
  `content_hash` 是解析文本哈希，回答「内容有没有变」。
  去重必须用 `file_hash`。反例：5 份不同的扫描件提取出的文本都是空字符串，
  它们的 `content_hash` 完全相同，用内容哈希去重会把 5 份文档误判成 1 份。
- **为什么需要 `evaluation_source_doc_id`**：
  评测集 `data/eval/dataset_v1.jsonl` 里的 `expected_doc_ids` 是按固定算法
  预先生成的。索引流水线必须产出完全相同的 ID，否则阶段 2 的 Recall / MRR
  全部对不上，评测结果无效。这个函数就是把该算法固化下来，
  并用单测保证 45 份语料全部可复现。
- 命名里的 `evaluation_source` 不是「只能用于评测」，而是标明这个 ID 的语义：
  它标识的是「评测集的来源条目」，即一组内容相同的文档共用同一 ID。
"""

from collections.abc import Sequence
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5

# UUID v5 的命名空间前缀。改动它会让全部历史 doc_id 失效，
# 评测集的 expected_doc_ids 也随之失配，因此这个值不可改。
EVALUATION_ID_PREFIX = "shopkeeper-brain/eval-source"

# 判定「是否需要 OCR」的字符阈值：整份文档去掉各页首尾空白后的总字符数
# 小于此值，视为扫描件（无文字层）。
# 取 100 而非 0 的原因：扫描件常带有极少量页眉页脚文字（几十个字符），
# 这些字符不构成可检索内容，若按 0 判定就会把它们当作有效文档入库。
SCANNED_DOCUMENT_CHAR_THRESHOLD = 100


def file_hash(pdf_bytes: bytes) -> str:
    """计算文件字节的 SHA-256。

    这是文档去重的唯一依据。

    Args:
        pdf_bytes: 文件原始字节。

    Returns:
        64 位十六进制字符串。
    """
    return sha256(pdf_bytes).hexdigest()


def content_hash(page_texts: Sequence[str]) -> str:
    """计算解析后文本的内容哈希。

    文本先去掉全部空白再拼接，避免排版差异导致同一内容算出不同哈希。

    Args:
        page_texts: 按页顺序排列的文本。

    Returns:
        64 位十六进制字符串；空文档返回空字符串哈希（仍是稳定的值）。
    """
    normalized = "".join("".join(text.split()) for text in page_texts)
    return sha256(normalized.encode("utf-8")).hexdigest()


def total_stripped_chars(page_texts: Sequence[str]) -> int:
    """统计各页去掉首尾空白后的字符总数。

    用于判定扫码件。注意这里只去首尾空白而非全部空白，
    与评测集的判定口径保持一致 —— 口径不一致会导致 ID 无法复现。

    Args:
        page_texts: 按页顺序排列的文本。

    Returns:
        字符总数。
    """
    return sum(len(text.strip()) for text in page_texts)


def looks_scanned(page_texts: Sequence[str]) -> bool:
    """判断文档是否缺少有效文字层。

    判定口径与 `evaluation_source_doc_id` 一致，保证两者不会给出矛盾结论 ——
    否则会出现「判定为有文字层、但 ID 走扫描件分支」的诡异情况。

    Args:
        page_texts: 按页顺序排列的文本。

    Returns:
        字符总数小于阈值时返回 True。
    """
    return total_stripped_chars(page_texts) < SCANNED_DOCUMENT_CHAR_THRESHOLD


def evaluation_source_doc_id(pdf_bytes: bytes, page_texts: Sequence[str]) -> str:
    """生成与评测集一致的文档 ID（UUID v5）。

    两分支设计的原因：
    - 有文字层：按内容分组。同一份手册常以多个型号名发布（如 G540 / S520 Gen2 /
      S540 内容完全相同），按内容分组能让它们共用同一 ID，与评测集的
      `expected_doc_ids` 对齐，也让「一份内容多型号」在库里只存一份。
    - 扫描件：按文件字节分组。扫描件提取不出文字，若按内容分组会把互不相关的
      扫描件合并成一份。按字节分组则每份文件各自独立。

    Args:
        pdf_bytes: 原始 PDF 字节。
        page_texts: 按页顺序排列的文本（PyMuPDF `page.get_text(sort=False)`）。

    Returns:
        标准 UUID 字符串，如 `83b318be-c28e-554f-9e02-170eb039dbec`。
    """
    if looks_scanned(page_texts):
        group_key = f"pdf:{file_hash(pdf_bytes)}"
    else:
        group_key = f"text:{content_hash(page_texts)}"
    return str(uuid5(NAMESPACE_URL, f"{EVALUATION_ID_PREFIX}/{group_key}"))
