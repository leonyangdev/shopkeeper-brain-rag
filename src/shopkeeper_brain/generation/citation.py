"""引用映射。

职责：把答案正文里的 `[n]` 编号映射回被引用的切片元数据，产出结构化引用。

在分层中的位置：能力层 generation 的纯逻辑模块，不调用 LLM、不访问存储。

设计要点：
- **为什么不在 Prompt 里让模型直接输出文件名**：模型复述文件名极易出错
  （少一个后缀、多一个空格、把合并组的型号写成另一个），而编号只是一位数字，
  错配概率低得多。编号到文件名的映射交给程序做，是确定性的。
- **为什么越界编号要单独暴露**：`[7]` 而上下文只有 5 条，说明模型在编造来源。
  静默丢弃会让答案看起来「没有引用问题」，但实际正文仍在引用不存在的资料。
  调用方需要知道这件事并记录告警，甚至据此判为不可信答案。
"""

import re
from dataclasses import dataclass

from shopkeeper_brain.core.answer import Citation
from shopkeeper_brain.core.retrieval import RetrievedChunk

# 只匹配纯数字方括号，避免误伤 Markdown 链接 `[文字](url)`。
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")

# 引用片段的最大长度。前端只需要足以核对结论的上下文，
# 整段放进回应体会让一次问答的载荷膨胀数倍。
_SNIPPET_MAX_CHARS = 200


def extract_citation_indices(text: str) -> list[int]:
    """按出现顺序提取正文中的引用编号（可能重复）。

    Args:
        text: 答案正文。

    Returns:
        编号列表，如 `[1] ... [2] ... [1]` → `[1, 2, 1]`。
    """
    return [int(token) for token in _CITATION_PATTERN.findall(text)]


@dataclass(frozen=True)
class CitationBuildResult:
    """引用映射结果。

    Args:
        citations: 成功映射的结构化引用，按编号升序。
        invalid_indices: 正文中出现但超出参考资料范围的编号。
            这些编号对应的内容无法溯源，必须由调用方记录告警。
        unused_indices: 参考资料中未被正文引用的编号。仅用于诊断，
            不一定是错误 —— 模型可能只用了部分资料。
    """

    citations: tuple[Citation, ...]
    invalid_indices: tuple[int, ...]
    unused_indices: tuple[int, ...]


class CitationBuilder:
    """把 `[n]` 映射成 `Citation`。"""

    def build(
        self,
        answer_text: str,
        chunks: list[RetrievedChunk],
    ) -> CitationBuildResult:
        """构建引用映射。

        Args:
            answer_text: LLM 返回的答案正文。
            chunks: 送入 Prompt 的参考资料，顺序与编号一致。

        Returns:
            映射结果。正文没有任何引用时 `citations` 为空元组。
        """
        mentioned = extract_citation_indices(answer_text)
        if not mentioned:
            return CitationBuildResult(
                citations=(),
                invalid_indices=(),
                unused_indices=tuple(range(1, len(chunks) + 1)),
            )

        chunk_count = len(chunks)
        valid_order: list[int] = []
        invalid: list[int] = []
        for index in mentioned:
            if 1 <= index <= chunk_count:
                if index not in valid_order:
                    valid_order.append(index)
            elif index not in invalid:
                invalid.append(index)

        citations = tuple(
            self._to_citation(index, chunks[index - 1]) for index in sorted(valid_order)
        )
        unused = tuple(
            index for index in range(1, chunk_count + 1) if index not in valid_order
        )
        return CitationBuildResult(
            citations=citations,
            invalid_indices=tuple(invalid),
            unused_indices=unused,
        )

    @staticmethod
    def _to_citation(index: int, chunk: RetrievedChunk) -> Citation:
        """把一条召回切片转换成引用。"""
        metadata = chunk.metadata
        return Citation(
            index=index,
            chunk_id=chunk.chunk_id,
            file_name=metadata.file_name,
            page_no=metadata.page_no,
            heading_path=metadata.heading_path,
            snippet=chunk.text.strip()[:_SNIPPET_MAX_CHARS],
        )
