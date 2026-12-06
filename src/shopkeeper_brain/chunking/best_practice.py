"""Markdown 最佳实践切片策略。

职责：按「标题切分 → 超长块递归切分 → 短块贪心合并 → 元数据组装」四步，
      把解析后的 Markdown 切成检索切片。规则来源于本地实验脚本
      `掌柜智库/split/best_practice_split.py`。

在分层中的位置：能力层 chunking 的具体实现，实现 `BaseChunker` 契约。
通过 `CHUNK_STRATEGY=best_practice` 启用，默认策略 `recursive` 不受影响。

设计要点：
- **为什么不直接依赖 LangChain 的两个切分器**：
  1. 本项目要求每个依赖都能解释用途；为一种可选策略引入
     `langchain-text-splitters` 不划算，项目已有自研切分层。
  2. `MarkdownHeaderTextSplitter` 与 `RecursiveCharacterTextSplitter`
     都不返回字符偏移，而本项目要靠偏移反查物理页码。原生实现可以
     在切分的同时保留偏移，页码映射比「整篇一页」精确得多。
  3. 参考脚本里的 Markdown 语法分隔符（`\\n#{1,6} ` 等）只有按正则解释
     才有意义；原生实现直接按正则处理，避免「写法像正则、实际按字面量
     匹配」的隐性偏差。
- **四步规则与参考脚本一致**：
  1. 按 h1~h4 标题切块，标题行保留在正文里（`strip_headers=False`）；
  2. 超过 `chunk_size` 的块按分隔符优先级递归切分，并保留 `chunk_overlap`；
  3. 小于 `min_chunk_size` 的块按「最近父标题相同」双向贪心合并；
  4. 同一父标题下被切成多块的，写入 `part` 序号。
- **`chunk_size` 不是硬上限**：短块合并可能让最终 chunk 超过上限
  （合并前每个片段已满足上限）。这是规则本身的取舍 —— 保住同源语义
  比死守字符数更重要，与参考脚本行为一致。
- **额外元数据写入 `extra` 而不是新增领域字段**：`title / parent_title /
  file_title / part` 是这套规则的产物，默认策略并不需要。放进预留的
  `extra` 兜底容器，既不改 Milvus schema，也不污染领域模型。

与默认 `RecursiveChunker` 的差异：
- 默认策略以「500 字窗口 + 80 字重叠」合并短节，`heading_path` 取窗口起点；
- 本策略以 300 字上限、30 字重叠切分，先按标题独立成块，再做同父标题合并，
  因此标题边界更严格，碎片也更少。两者完全独立，切换只改配置。
"""

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from shopkeeper_brain.chunking.base import BaseChunker
from shopkeeper_brain.config.constants import CHUNK_ID_TEMPLATE
from shopkeeper_brain.core.chunk import Chunk, ChunkMetadata
from shopkeeper_brain.core.document import DocumentMetadata, ParsedDocument
from shopkeeper_brain.core.enums import SectionType
from shopkeeper_brain.utils.text import estimate_token_count

# 参与切分的标题层级，与参考脚本一致。
# 更深的层级（h5/h6）在手册里几乎不出现，纳入切分只会制造更多碎片。
_HEADING_LINE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")

# 递归切分的分隔符优先级，直接沿用参考脚本的定义。
# 前五项是 Markdown 语法边界，必须按正则解释（见模块 docstring 的说明）；
# 其余是字面量分隔符。空字符串表示「没有分隔符可用时逐字符硬切」。
_SEPARATORS: tuple[str, ...] = (
    r"\n#{1,6} ",
    r"\n```\n",
    r"\n\*{3,}\n",
    r"\n-{3,}\n",
    r"\n_{3,}\n",
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    ".",
    "!",
    "?",
    ";",
    " ",
)
_REGEX_SEPARATORS = frozenset(_SEPARATORS[:5])

# 用切分结果的前若干字符回查偏移。取 24 是因为它足够长到不误匹配、
# 又足够短到能落在任何非空片段里；片段被 strip 后首字符就是正文。
_OFFSET_PROBE_LENGTH = 24


@dataclass
class _Block:
    """切分过程中的一个文本块。

    用可变 dataclass 而不是 frozen：短块合并需要原地拼接文本，
    为此复制整个 dataclass 没有意义。

    Args:
        text: 块文本（标题行保留 Markdown 前缀）。
        offset: 块首字符在整篇 Markdown 中的偏移，用于反查页码。
        heading_path: 完整标题路径，如 `手册 > 第一章 > 1.1 安装`。
        parent_title: 最近一级标题，短块合并按它判断是否同源。
        part: 同一父标题下被切成多块时的序号，从 1 开始。
    """

    text: str
    offset: int
    heading_path: str
    parent_title: str
    part: int | None = None


class BestPracticeChunker(BaseChunker):
    """标题感知 + 短块合并的 Markdown 切片器。"""

    def __init__(
        self,
        chunk_size: int = 300,
        chunk_overlap: int = 30,
        min_chunk_size: int = 80,
    ) -> None:
        """初始化。

        Args:
            chunk_size: 单个切片的长度上限（字符）。
            chunk_overlap: 相邻切片的目标重叠字符数。
            min_chunk_size: 低于该长度的块尝试与同父标题的相邻块合并。

        Raises:
            ValueError: 参数不自洽（非正数、重叠不小于块大小等）。
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size 必须为正数，实际收到 {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap 不能为负数，实际收到 {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap({chunk_overlap}) 必须小于 chunk_size({chunk_size})，"
                "否则切分窗口无法向前推进"
            )
        if min_chunk_size < 0:
            raise ValueError(f"min_chunk_size 不能为负数，实际收到 {min_chunk_size}")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._min_chunk_size = min_chunk_size

    def chunk(
        self,
        document: ParsedDocument,
        metadata: DocumentMetadata,
    ) -> list[Chunk]:
        """切分文档。

        Args:
            document: 解析产物，提供 Markdown 与页偏移。
            metadata: 文档元数据，切片从中继承 doc_id、文件名、租户等字段。

        Returns:
            按文档内顺序排列的切片。空文档返回空列表，不抛异常。
        """
        if not document.markdown.strip():
            return []

        blocks = _split_by_headings(document.markdown)
        pieces = self._split_long_blocks(blocks)
        merged = _merge_short_blocks(pieces, self._min_chunk_size)

        created_at = datetime.now(UTC)
        file_title = Path(metadata.primary_file_name).stem or metadata.primary_file_name
        chunks: list[Chunk] = []
        for index, block in enumerate(merged):
            title = block.heading_path or file_title
            extra = {
                "title": title,
                "parent_title": block.parent_title or title,
                "file_title": file_title,
            }
            if block.part is not None:
                extra["part"] = str(block.part)

            page_no = document.page_no_at(block.offset)
            page_end = document.page_no_at(block.offset + max(len(block.text) - 1, 0))
            chunks.append(
                Chunk(
                    text=block.text,
                    metadata=ChunkMetadata(
                        chunk_id=CHUNK_ID_TEMPLATE.format(
                            doc_id=metadata.doc_id,
                            index=index,
                        ),
                        doc_id=metadata.doc_id,
                        chunk_index=index,
                        file_name=metadata.primary_file_name,
                        page_no=page_no,
                        page_range=tuple(range(page_no, page_end + 1)),
                        heading_path=block.heading_path,
                        section_type=_infer_section_type(block.text),
                        char_count=len(block.text),
                        token_count=estimate_token_count(block.text),
                        tenant_id=metadata.tenant_id,
                        is_active=True,
                        created_at=created_at,
                        extra=extra,
                    ),
                )
            )
        return chunks

    def _split_long_blocks(self, blocks: list[_Block]) -> list[_Block]:
        """对超过长度上限的块做递归切分。

        Args:
            blocks: 标题切分后的块。

        Returns:
            每个块都不超过 `chunk_size` 的片段列表。未超限的块原样保留，
            因此偏移与元数据不会因为「没切」而改变。
        """
        pieces: list[_Block] = []
        for block in blocks:
            if len(block.text) <= self._chunk_size:
                pieces.append(block)
                continue

            search_from = 0
            for text in self._split_text(block.text, _SEPARATORS):
                offset = _locate(block.text, text, search_from)
                # 下一片段可能与前一片重叠：从「预计重叠区起点」继续找，
                # 而不是从当前偏移 +1。后者在重复文本（如连续「甲」）上
                # 会一直锚在同一个小位置，导致页码严重漂移。
                search_from = max(
                    offset + 1,
                    offset + len(text) - self._chunk_overlap - _OFFSET_PROBE_LENGTH,
                )
                pieces.append(
                    _Block(
                        text=text,
                        offset=block.offset + offset,
                        heading_path=block.heading_path,
                        parent_title=block.parent_title,
                    )
                )
        return pieces

    def _split_text(self, text: str, separators: tuple[str, ...]) -> list[str]:
        """用分隔符优先级把文本递归切到长度上限以内。

        算法与 `RecursiveCharacterTextSplitter` 的思路一致：
        找到第一个在文本中出现的分隔符 → 按它切段 → 合并短段到不超过上限
        → 仍然超长的段换下一个分隔符继续递归。

        Args:
            text: 待切文本。
            separators: 当前可用的分隔符序列（从高优先级到低优先级）。

        Returns:
            不超过 `chunk_size` 的文本片段，片段之间保留重叠。
        """
        separator = ""
        remaining: tuple[str, ...] = ()
        for index, candidate in enumerate(separators):
            if candidate == "":
                break
            if _has_separator(text, candidate):
                separator = candidate
                remaining = separators[index + 1 :]
                break

        segments = _split_keeping_separator(text, separator, self._chunk_size)
        chunks: list[str] = []
        pending: list[str] = []
        for segment in segments:
            if len(segment) < self._chunk_size:
                pending.append(segment)
                continue
            if pending:
                chunks.extend(self._merge_segments(pending))
                pending = []
            if remaining:
                chunks.extend(self._split_text(segment, remaining))
            else:
                # 最后一层分隔符仍无法把片段切短（例如超长英文单词），
                # 只能硬切。这里不能再递归 `_split_text`，否则硬切出的
                # 等长片段会再次进入同一分支，形成死循环。
                chunks.extend(_hard_cut(segment, self._chunk_size))
        if pending:
            chunks.extend(self._merge_segments(pending))
        return [chunk for chunk in chunks if chunk.strip()]

    def _merge_segments(self, segments: list[str]) -> list[str]:
        """把短片段贪心合并到不超过上限，并在相邻结果间制造重叠。

        Args:
            segments: 都不超过 `chunk_size` 的片段。

        Returns:
            合并后的文本片段。
        """
        chunks: list[str] = []
        current: list[str] = []
        current_size = 0
        for segment in segments:
            if current and current_size + len(segment) > self._chunk_size:
                text = "".join(current).strip()
                if text:
                    chunks.append(text)
                current, current_size = self._take_overlap(current)
            current.append(segment)
            current_size += len(segment)
        if current:
            text = "".join(current).strip()
            if text:
                chunks.append(text)
        return chunks

    def _take_overlap(self, current: list[str]) -> tuple[list[str], int]:
        """取当前窗口尾部的若干完整片段作为下一窗口的重叠部分。

        Args:
            current: 刚封箱的窗口片段。

        Returns:
            `(重叠片段, 重叠字符数)`。没有配置重叠时返回空列表。
        """
        if self._chunk_overlap == 0:
            return [], 0
        kept: list[str] = []
        kept_size = 0
        for segment in reversed(current):
            if kept_size + len(segment) > self._chunk_overlap:
                break
            kept.insert(0, segment)
            kept_size += len(segment)
        return kept, kept_size


def _split_by_headings(markdown: str) -> list[_Block]:
    """按 h1~h4 标题把全文切成块。

    标题行保留在块内（与参考脚本的 `strip_headers=False` 一致）：像
    「内存安装」这种标题本身就是高价值检索词，丢掉会让正文与标题分离。

    Args:
        markdown: 全文 Markdown。

    Returns:
        按出现顺序排列的块。首个标题之前的封面/目录作为 `heading_path=""`
        的一块保留。
    """
    blocks: list[_Block] = []
    stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_offset = 0
    current_path = ""
    current_parent = ""
    offset = 0

    def flush() -> None:
        nonlocal current_lines
        text = _clean_text("\n".join(current_lines))
        if text:
            blocks.append(
                _Block(
                    text=text,
                    offset=current_offset,
                    heading_path=current_path,
                    parent_title=current_parent,
                )
            )
        current_lines = []

    for raw_line in markdown.splitlines(keepends=True):
        line = raw_line.rstrip("\n")
        match = _HEADING_LINE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            # 回退到比当前更浅的层级，保证路径不会出现「1.1 > 2.1」这种
            # 不合法嵌套（与默认切分器的标题栈规则一致）。
            stack = [item for item in stack if item[0] < level]
            stack.append((level, title))
            current_offset = offset
            current_path = " > ".join(item[1] for item in stack)
            current_parent = title
            current_lines = [line.rstrip()]
        else:
            if not current_lines:
                current_offset = offset
                current_path = " > ".join(item[1] for item in stack)
                current_parent = stack[-1][1] if stack else ""
            current_lines.append(line)
        offset += len(raw_line)

    flush()
    return blocks


def _merge_short_blocks(blocks: list[_Block], min_chunk_size: int) -> list[_Block]:
    """按「最近父标题相同」双向贪心合并短块。

    正向合并处理「短块后面跟着同源短块」；封箱前的回并处理「大块末尾
    拖着一个同源短碎片」（常见于代码块被切出的尾部几行）。

    Args:
        blocks: 已满足长度上限的块。
        min_chunk_size: 判定「短块」的阈值。

    Returns:
        合并后的块，已写入 `part` 序号。
    """
    if not blocks:
        return []

    current = blocks[0]
    merged: list[_Block] = []
    for nxt in blocks[1:]:
        # 只有标题、没有正文的短块（如「## 二、测量功能详解」紧跟「### 2.1」）
        # 不该单独成块：它既没有检索价值，又会让标题与子章节分离。
        # 把它前插到下一块，并沿用下一块的标题路径，使引用定位到真正的
        # 子章节（与参考脚本的合并结果一致）。
        if _is_short(current, min_chunk_size) and _is_heading_only(current):
            nxt.text = current.text.rstrip() + "\n\n" + nxt.text.lstrip()
            nxt.offset = current.offset
            current = nxt
            continue

        if _is_short(current, min_chunk_size) and _same_parent(current, nxt):
            _merge_into(current, nxt)
            continue

        if _is_short(current, min_chunk_size):
            if merged and _same_parent(merged[-1], current):
                _merge_into(merged[-1], current)
            else:
                merged.append(current)
        else:
            merged.append(current)
        current = nxt

    if _is_short(current, min_chunk_size):
        if not (merged and _same_parent(merged[-1], current)):
            merged.append(current)
    else:
        merged.append(current)

    _assign_parts(merged)
    return merged


def _assign_parts(blocks: list[_Block]) -> None:
    """给同一父标题下被拆成多块的切片写入 part 序号。

    单独成块的章节（无论是否经历过合并）不写 part，避免给绝大多数切片
    增加一个恒为 1 的无意义字段。

    Args:
        blocks: 已合并完成的块，原地写入 `part`。
    """
    groups: dict[str, list[_Block]] = {}
    for block in blocks:
        key = block.parent_title or block.heading_path
        groups.setdefault(key, []).append(block)
    for group in groups.values():
        if len(group) > 1:
            for index, block in enumerate(group, start=1):
                block.part = index
        else:
            group[0].part = None


def _is_short(block: _Block, min_chunk_size: int) -> bool:
    """块是否低于合并阈值。"""
    return len(block.text) < min_chunk_size


def _is_heading_only(block: _Block) -> bool:
    """块是否只由标题行组成（没有任何正文）。

    连续多个标题行（如 `## 章` + `### 节`）也算，它们会一起并入后续正文。
    """
    lines = [line for line in block.text.splitlines() if line.strip()]
    return bool(lines) and all(_HEADING_LINE.match(line) for line in lines)


def _same_parent(left: _Block, right: _Block) -> bool:
    """两个块是否属于同一个最近父标题。"""
    return left.parent_title == right.parent_title


def _merge_into(target: _Block, source: _Block) -> None:
    """把 source 拼到 target 尾部，保留 target 的偏移与标题归属。"""
    target.text = target.text.rstrip() + "\n\n" + source.text.lstrip()


def _has_separator(text: str, separator: str) -> bool:
    """判断分隔符是否在文本中出现（Markdown 语法项按正则匹配）。"""
    if separator in _REGEX_SEPARATORS:
        return re.search(separator, text) is not None
    return separator in text


def _split_keeping_separator(
    text: str,
    separator: str,
    limit: int,
) -> list[str]:
    """按分隔符切段，并把分隔符保留在前一段末尾。

    保留分隔符是为了不丢中文句号、Markdown 标题行等结构信息。参考脚本
    在合并时会补回分隔符，这里直接保留，行为更直观，也便于计算偏移。

    Args:
        text: 待切文本。
        separator: 分隔符；空字符串表示逐字符硬切。
        limit: 硬切时的单段长度上限。

    Returns:
        片段列表。按字面量切分时最后一段可能为空，会被丢弃。
    """
    if separator == "":
        return _hard_cut(text, limit)

    if separator in _REGEX_SEPARATORS:
        parts = re.split(f"({separator})", text)
        segments: list[str] = []
        buffer = ""
        for part in parts:
            if not part:
                continue
            if re.fullmatch(separator, part):
                buffer += part
                segments.append(buffer)
                buffer = ""
            else:
                buffer += part
        if buffer:
            segments.append(buffer)
        return segments

    parts = text.split(separator)
    segments = [part + separator for part in parts[:-1]]
    if parts[-1]:
        segments.append(parts[-1])
    return segments


def _hard_cut(text: str, limit: int) -> list[str]:
    """按固定长度硬切，保证任何文本最终都能被切到上限以内。"""
    return [text[index : index + limit] for index in range(0, len(text), limit)]


def _locate(text: str, fragment: str, search_from: int) -> int:
    """在父文本中定位片段起点。

    切分过程中片段可能被 `strip()`，直接按长度累加会漂移；用片段开头的
    特征串回查更稳。找不到时退回 `search_from`，页码最多错一页，
    不会中断索引。

    Args:
        text: 父文本。
        fragment: 切分出的片段。
        search_from: 从该位置开始搜索，避免相同内容匹配到前面的副本。

    Returns:
        片段在父文本中的起始偏移。
    """
    probe = fragment.strip()[:_OFFSET_PROBE_LENGTH]
    if not probe:
        return search_from
    index = text.find(probe, search_from)
    return index if index != -1 else search_from


def _clean_text(text: str) -> str:
    """把连续空行压缩为最多一个空行，并去掉首尾空白。"""
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _infer_section_type(text: str) -> SectionType:
    """推断切片版面类型。

    与默认切分器保持同样的粗分类规则，供后续分类型策略使用。刻意不
    从 `recursive.py` 导入：两个策略必须能各自独立演进，共用私有函数
    会让「改一个影响另一个」，违背策略隔离。
    """
    if text.count("|") >= 4 or text.count("\t") >= 2 or "<table" in text.lower():
        return SectionType.TABLE
    if any(word in text for word in ("警告", "注意", "危险", "小心", "严禁")):
        return SectionType.WARNING
    return SectionType.BODY
