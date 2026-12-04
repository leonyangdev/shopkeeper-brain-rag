"""递归字符切分器。

职责：把 Markdown 按标题分节，再在节内按分隔符优先级递归切成定长 chunk，
      同时保留 heading_path 与页码。

在分层中的位置：能力层 chunking 的具体实现，实现 `BaseChunker` 契约。

设计要点：
- **为什么先按标题分节，但允许短节合并**：`heading_path` 是引用溯源与后续
  精排的重要特征，不能让一个 chunk 横跨两个完全不同的章节。但手册里大量
  「3.2.1 电池」这类小节只有一两行，若每节强制独立成 chunk，会产生大量
  几十字的碎片（实测一份 2 万字手册切出 271 块，平均 77 字），既浪费向量库
  空间，也让检索排序被碎片淹没。折中方案是：标题仍是优先切分点，但相邻的
  短节会被合进同一个窗口，`heading_path` 取窗口起点所在节的路径。
- **为什么节内还要递归切分**：手册的单个小节可能有几千字，超过嵌入模型的
  有效语义窗口。递归切分的含义是：优先在段落边界切，其次在句号切，
  再不济在逗号或空格切，最后才硬切。这样能尽量避免把一句话劈成两半。
- **为什么 overlap 用「回退整片」而不是字符级复制**：字符级复制会在下一个
  chunk 开头产生半句话，污染嵌入语义；回退整片让重叠部分是完整句子/段落，
  代价是实际重叠量略大于配置值。对于检索，这比精确控制字符数更重要。
- **页码为什么从偏移推导**：chunk 文本经过切分与拼接，页码不能靠数换行得到。
  `ParsedDocument.page_offsets` 记录了每页起点，用 chunk 首字符偏移二分查找
  即可得到准确页码。跨页 chunk 记录 `page_range`。
"""

import re
from dataclasses import dataclass
from datetime import UTC, datetime

from shopkeeper_brain.chunking.base import BaseChunker
from shopkeeper_brain.config.constants import CHUNK_ID_TEMPLATE
from shopkeeper_brain.core.chunk import Chunk, ChunkMetadata
from shopkeeper_brain.core.document import DocumentMetadata, ParsedDocument
from shopkeeper_brain.core.enums import SectionType
from shopkeeper_brain.utils.text import estimate_token_count

# Markdown 标题行：`### 3.2 硬件安装`
_HEADING_LINE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")

# 递归切分的分隔符优先级。中文文档里「。」是最可靠的句子边界，
# 逗号次之；空格放最后是为了英文长句。
_SEPARATORS = ("\n\n", "\n", "。", "！", "？", "；", "，", " ")

# 切分点不能落在片段太靠前的位置，否则一个 chunk 只有几个字，
# 会制造大量无意义的短切片。
_MIN_CUT_RATIO = 0.4


@dataclass(frozen=True)
class _Section:
    """一个标题下的内容。"""

    heading_path: str
    lines: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class _Piece:
    """一个不超过长度上限的文本片段。

    Args:
        text: 片段文本。
        offset: 在 Markdown 中的起始偏移。
        heading_path: 片段所属的标题路径，用于窗口起点定位。
    """

    text: str
    offset: int
    heading_path: str


class RecursiveChunker(BaseChunker):
    """标题感知的递归字符切分器。"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80) -> None:
        """初始化。

        Args:
            chunk_size: 单个 chunk 的目标最大字符数。
            chunk_overlap: 相邻 chunk 的目标重叠字符数。

        Raises:
            ValueError: 参数不自洽（重叠不小于块大小会导致无法前进）。
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size 必须为正数，实际收到 {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap 不能为负数，实际收到 {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap({chunk_overlap}) 必须小于 chunk_size({chunk_size})，"
                "否则窗口无法向前推进"
            )
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def chunk(
        self,
        document: ParsedDocument,
        metadata: DocumentMetadata,
    ) -> list[Chunk]:
        """切分文档。

        Args:
            document: 解析产物。
            metadata: 文档元数据。

        Returns:
            切片列表。文本为空时返回空列表。
        """
        if not document.markdown.strip():
            return []

        sections = self._split_sections(document.markdown)
        # 节内每个片段的目标长度要预留重叠空间，保证拼接后不超过 chunk_size。
        piece_limit = max(1, self._chunk_size - self._chunk_overlap)
        created_at = datetime.now(UTC)

        chunks: list[Chunk] = []
        # 先把所有节都切成片段，再统一合并窗口。这样短节之间可以自然合并，
        # 不会被「每节至少一块」的规则制造大量碎片。
        pieces: list[_Piece] = []
        for section in sections:
            pieces.extend(self._split_section(section, piece_limit))

        for text, start_offset, heading_path in self._merge_with_overlap(pieces):
            chunk_index = len(chunks)
            page_no = document.page_no_at(start_offset)
            page_end = document.page_no_at(start_offset + max(len(text) - 1, 0))
            chunks.append(
                Chunk(
                    text=text,
                    metadata=ChunkMetadata(
                        chunk_id=CHUNK_ID_TEMPLATE.format(
                            doc_id=metadata.doc_id,
                            index=chunk_index,
                        ),
                        doc_id=metadata.doc_id,
                        chunk_index=chunk_index,
                        file_name=metadata.primary_file_name,
                        page_no=page_no,
                        page_range=tuple(range(page_no, page_end + 1)),
                        heading_path=heading_path,
                        section_type=self._infer_section_type(text),
                        char_count=len(text),
                        token_count=estimate_token_count(text),
                        tenant_id=metadata.tenant_id,
                        is_active=True,
                        created_at=created_at,
                    ),
                )
            )
        return chunks

    @staticmethod
    def _split_sections(markdown: str) -> list[_Section]:
        """按 Markdown 标题把全文分成若干节。

        标题行本身也会进入该节内容（去掉 `#` 前缀），因为它通常包含
        「内存安装」这类高价值检索词，丢掉会让标题正文分离后召回变差。

        Args:
            markdown: 全文 Markdown。

        Returns:
            按出现顺序排列的节。首个标题之前的前言（封面、目录）作为
            `heading_path=""` 的一节保留。
        """
        sections: list[_Section] = []
        stack: list[tuple[int, str]] = []
        current_path = ""
        current_lines: list[tuple[int, str]] = []
        offset = 0

        for raw_line in markdown.splitlines(keepends=True):
            line = raw_line.rstrip("\n")
            match = _HEADING_LINE.match(line)
            if match:
                if current_lines:
                    sections.append(
                        _Section(heading_path=current_path, lines=tuple(current_lines))
                    )
                level = len(match.group(1))
                title = match.group(2).strip()
                # 回退到比当前标题更浅的层级，保证路径不会出现
                # 「2.1 > 3.2」这种不合法嵌套。
                stack = [item for item in stack if item[0] < level]
                stack.append((level, title))
                current_path = " > ".join(item[1] for item in stack)
                current_lines = [(offset, f"{title}\n")]
            else:
                current_lines.append((offset, raw_line))
            offset += len(raw_line)

        if current_lines:
            sections.append(
                _Section(heading_path=current_path, lines=tuple(current_lines))
            )
        return sections

    def _split_section(
        self,
        section: _Section,
        limit: int,
    ) -> list[_Piece]:
        """把一节内容切成不超过 limit 的片段。

        Args:
            section: 待切分的节。
            limit: 单片段最大字符数。

        Returns:
            片段列表。片段保留了原始起始偏移，用于反查页码。
        """
        pieces: list[_Piece] = []
        buffer = ""
        buffer_offset: int | None = None

        for offset, raw in section.lines:
            if not raw.strip():
                # 空行保留为段落分隔，但只在已有内容时追加，避免开头堆空行。
                if buffer:
                    buffer += "\n"
                continue
            if buffer_offset is None:
                buffer_offset = offset
            buffer += raw
            while len(buffer) > limit:
                cut = self._best_cut(buffer, limit)
                piece_text = buffer[:cut].strip()
                if piece_text:
                    pieces.append(
                        _Piece(
                            text=piece_text,
                            offset=buffer_offset,
                            heading_path=section.heading_path,
                        )
                    )
                buffer = buffer[cut:]
                buffer_offset += cut

        if buffer.strip() and buffer_offset is not None:
            pieces.append(
                _Piece(
                    text=buffer.strip(),
                    offset=buffer_offset,
                    heading_path=section.heading_path,
                )
            )
        return pieces

    @staticmethod
    def _best_cut(text: str, limit: int) -> int:
        """在 limit 附近寻找最佳切分点。

        按分隔符优先级从高到低尝试；找不到合适位置时硬切，保证循环前进。

        Args:
            text: 待切文本。
            limit: 允许的最大切分位置。

        Returns:
            切分位置（不含）。
        """
        minimum = int(limit * _MIN_CUT_RATIO)
        for separator in _SEPARATORS:
            position = text.rfind(separator, minimum, limit)
            if position != -1:
                return position + len(separator)
        return limit

    def _merge_with_overlap(
        self,
        pieces: list[_Piece],
    ) -> list[tuple[str, int, str]]:
        """把片段合并成不超过 chunk_size 的窗口，并让相邻窗口重叠。

        Args:
            pieces: 已满足长度上限、跨节排列的片段。

        Returns:
            `(窗口文本, 起始偏移, 起始节的 heading_path)` 列表。
            标题路径取窗口起点所在节 —— 窗口可能合并了后续短节，
            但引用展示以起点章节为准最符合读者预期。
        """
        windows: list[tuple[str, int, str]] = []
        index = 0
        total = len(pieces)

        while index < total:
            batch = [pieces[index]]
            size = len(pieces[index].text)
            cursor = index + 1
            while cursor < total:
                candidate = len(pieces[cursor].text) + 1  # +1 为拼接换行
                if size + candidate > self._chunk_size:
                    break
                batch.append(pieces[cursor])
                size += candidate
                cursor += 1

            text = "\n".join(piece.text for piece in batch).strip()
            if text:
                windows.append((text, batch[0].offset, batch[0].heading_path))

            if cursor >= total:
                break
            if self._chunk_overlap == 0:
                index = cursor
                continue

            # 回退整片直到累计长度达到重叠目标，使下一窗口以完整句子开头。
            back = cursor
            overlap_chars = 0
            probe = cursor - 1
            while probe > index and overlap_chars < self._chunk_overlap:
                overlap_chars += len(pieces[probe].text)
                back = probe
                probe -= 1
            # 回退没有前进时必须强制前进，否则死循环。
            index = back if back > index else cursor

        return windows

    @staticmethod
    def _infer_section_type(text: str) -> SectionType:
        """推断切片版面类型。

        只做粗分类，供阶段 5 的分类型策略使用；阶段 1 不改变切分行为。

        Args:
            text: 切片文本。

        Returns:
            版面类型。
        """
        if text.count("|") >= 4 or text.count("\t") >= 2:
            return SectionType.TABLE
        if any(word in text for word in ("警告", "注意", "危险", "小心", "严禁")):
            return SectionType.WARNING
        return SectionType.BODY
