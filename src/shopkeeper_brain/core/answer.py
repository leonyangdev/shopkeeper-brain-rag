"""答案与引用领域模型。

职责：定义生成阶段的输出结构，重点是「答案必须可溯源」这条硬约束。

在分层中的位置：领域层 core/，被 generation / api 共同引用。

设计要点：
- 引用不是纯文本里的 `[1]`，而是结构化的 Citation 对象。
  纯文本引用无法被程序校验 —— 一旦 LLM 编出 `[7]` 而上下文只有 5 条，
  只能靠人眼发现。结构化后可以断言「每个引用编号都必须能映射到真实 chunk」。
- 用 AnswerStatus 显式区分应答与拒答，使拒答率成为可统计指标。
  若只靠答案文本判断，评测脚本就得做文本匹配，既不可靠也难以复现。
"""

import re
from dataclasses import dataclass

from shopkeeper_brain.core.enums import AnswerStatus


@dataclass(frozen=True)
class Citation:
    """答案中的一条引用。

    Args:
        index: 答案正文中的引用编号，从 1 开始，对应 `[1]`。
        chunk_id: 被引用的切片主键。
        file_name: 文件名，用户据此找到原始文档。
        page_no: 物理页码，用户据此翻到具体页。
        heading_path: 标题路径，帮助用户在页内快速定位。
        snippet: 原文片段，前端可折叠展示，让用户不必翻 PDF 就能核对。
    """

    index: int
    chunk_id: str
    file_name: str
    page_no: int = 1
    heading_path: str = ""
    snippet: str = ""

    def as_label(self) -> str:
        """渲染成引用标签，如 `[1] 用户指南.pdf 第 12 页`。"""
        parts = [f"[{self.index}] {self.file_name}"]
        if self.page_no:
            parts.append(f"第 {self.page_no} 页")
        return " ".join(parts)


@dataclass(frozen=True)
class Answer:
    """一次问答的完整输出。

    Args:
        text: 答案正文，内含 `[n]` 引用标记。
        citations: 结构化引用列表，与正文编号一一对应。
        status: 应答或拒答。
        refused_reason: 拒答原因，便于分析拒答是否合理
            （是知识库确实没有，还是检索没召回）。
        trace_id: 贯穿整条链路的追踪 ID，日志与前端共用。
    """

    text: str
    citations: tuple[Citation, ...] = ()
    status: AnswerStatus = AnswerStatus.ANSWERED
    refused_reason: str = ""
    trace_id: str = ""

    @property
    def is_refused(self) -> bool:
        """是否拒答。"""
        return self.status is AnswerStatus.REFUSED

    def validate_citations(self) -> list[str]:
        """校验正文引用编号与结构化引用是否一致。

        为什么要在领域模型上提供这个方法：防幻觉的最后一道闸门。
        LLM 可能生成上下文中不存在的编号，或漏掉某个编号，
        这些情况都应该在返回给用户前被捕获，而不是让人靠眼睛发现。

        Returns:
            问题描述列表，空列表表示一致。
        """
        problems: list[str] = []
        declared = {citation.index for citation in self.citations}
        mentioned = {int(token) for token in _extract_citation_numbers(self.text)}
        if missing := mentioned - declared:
            problems.append(f"正文引用了不存在的编号: {sorted(missing)}")
        if unused := declared - mentioned:
            problems.append(f"引用列表存在未被正文使用的编号: {sorted(unused)}")
        if len(self.citations) != len(declared):
            problems.append(
                f"引用编号重复: 共 {len(self.citations)} 条，唯一 {len(declared)} 个"
            )
        return problems


def _extract_citation_numbers(text: str) -> list[str]:
    """从正文中提取 `[n]` 形式的引用编号。

    只匹配纯数字方括号，避免误伤 Markdown 链接 `[文字](url)`。
    """
    return re.findall(r"\[(\d+)\]", text)
