"""评测集加载与校验。

职责：把 JSONL 评测集读成强类型对象，并在跑指标之前检查分布与标注完整性。

在分层中的位置：能力层 evaluation 的数据入口。

设计要点：
- **为什么要在加载时强校验**：80 题的维度分布（32/16/12/8/12）是实验结论
  可比性的前提。若某次改动误删了两道 `multi_hop` 题，总分可能反而上升，
  而原因不是算法变好，是难题变少了。与其事后怀疑，不如开跑前直接报错。
- **为什么 `out_of_scope` 允许空 `expected_chunk_ids`**：这类题本来就要求
  「检索不到依据」，给它标黄金 chunk 自相矛盾。它们不参与 Recall/MRR，
  而是参与拒答率统计。
- **为什么不把 `expected_evidence` 读进模型**：证据（文件名、页码、原文片段）
  是标注过程的人读材料，指标计算只需要 chunk ID。保持模型精简，
  避免评测代码与标注文件格式过度耦合。
"""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from shopkeeper_brain.exceptions import EvaluationError

# PLAN §6.2 规定的五维度分布。顺序固定，报告按此顺序输出。
EXPECTED_DIMENSION_DISTRIBUTION: dict[str, int] = {
    "single_hop": 32,
    "multi_hop": 16,
    "exact_code": 12,
    "table_figure": 8,
    "out_of_scope": 12,
}

# 超出范围题不参与检索指标，允许没有黄金 chunk。
_DIMENSION_WITHOUT_CHUNKS = "out_of_scope"

# 证据真实存在但当前索引没有覆盖到（如正文排版为图片）。
# 这类题不能伪造黄金 chunk，否则会把「检索器没命中」变成「命中了一个
# 实际不含答案的段落」，指标会虚高。
_STATUS_EVIDENCE_NOT_INDEXED = "evidence_not_indexed"


@dataclass(frozen=True)
class EvalQuestion:
    """一道评测题。

    Args:
        question_id: 题号，如 `q001`。
        question: 题面。只把这句话提交给系统。
        dimension: 维度标签，见 `EXPECTED_DIMENSION_DISTRIBUTION`。
        difficulty: 难度标签，仅用于分析，不参与指标计算。
        answerable: 是否应当作答。False 表示应当拒答。
        expected_doc_ids: 黄金文档 ID。用于诊断「召回到文档但没定位到段落」。
        expected_chunk_ids: 黄金切片 ID。检索指标的判定依据。
        reference_answer: 参考答案，生成质量人工判定时使用。
        split: `dev` 或 `test`。
        tags: 主题标签，便于按主题切片分析。
        annotation_status: 标注状态。`evidence_not_indexed` 表示证据在
            PDF 中真实存在，但当前解析/索引没有覆盖到（典型是正文以图片
            形式排版），这类题不参与检索指标，并在报告中单独列出。
    """

    question_id: str
    question: str
    dimension: str
    difficulty: str
    answerable: bool
    expected_doc_ids: tuple[str, ...]
    expected_chunk_ids: tuple[str, ...]
    reference_answer: str = ""
    split: str = "test"
    tags: tuple[str, ...] = ()
    annotation_status: str = ""

    @property
    def is_scored_by_retrieval(self) -> bool:
        """是否参与检索指标。

        没有黄金 chunk 的题（目前只有 `out_of_scope`）无法计算召回，
        强行计入会把分母撑大、让指标虚高。
        """
        return bool(self.expected_chunk_ids)


def load_eval_set(path: Path) -> list[EvalQuestion]:
    """加载 JSONL 评测集。

    Args:
        path: 评测集路径。

    Returns:
        题目列表，顺序与文件一致。

    Raises:
        EvaluationError: 文件不存在、JSON 解析失败或必填字段缺失。
    """
    if not path.is_file():
        raise EvaluationError(f"评测集不存在：{path}")

    questions: list[EvalQuestion] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
                questions.append(_row_to_question(row))
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise EvaluationError(
                    f"评测集第 {line_number} 行格式错误：{error}"
                ) from error
    if not questions:
        raise EvaluationError(f"评测集为空：{path}")
    return questions


def _row_to_question(row: dict) -> EvalQuestion:
    """把一行 JSON 转成领域对象。"""
    return EvalQuestion(
        question_id=str(row["id"]),
        question=str(row["question"]),
        dimension=str(row["dimension"]),
        difficulty=str(row.get("difficulty", "")),
        answerable=bool(row.get("answerable", True)),
        expected_doc_ids=tuple(row.get("expected_doc_ids") or ()),
        expected_chunk_ids=tuple(row.get("expected_chunk_ids") or ()),
        reference_answer=str(row.get("reference_answer", "")),
        split=str(row.get("split", "test")),
        tags=tuple(row.get("tags") or ()),
        annotation_status=str(row.get("chunk_annotation_status", "")),
    )


def summarize_dimensions(questions: list[EvalQuestion]) -> dict[str, int]:
    """统计各维度题数。

    返回的字典包含分布表中出现过的全部维度，缺失维度补 0，
    这样报告里不会因为某维度全缺而静默消失。
    """
    counts = Counter(question.dimension for question in questions)
    return {
        dimension: counts.get(dimension, 0)
        for dimension in EXPECTED_DIMENSION_DISTRIBUTION
    }


def validate_eval_set(
    questions: list[EvalQuestion],
    *,
    require_full_distribution: bool = True,
) -> None:
    """校验评测集可用于计算指标。

    Args:
        questions: 已加载的题目。
        require_full_distribution: 是否要求 80 题完整分布。跑 `dev` 子集或
            调试时传 False。

    Raises:
        EvaluationError: 题号重复、维度未知、分布不符或标注缺失。
    """
    ids = [question.question_id for question in questions]
    if duplicates := sorted({item for item in ids if ids.count(item) > 1}):
        raise EvaluationError(f"题号重复：{duplicates}")

    unknown = sorted(
        {question.dimension for question in questions}
        - set(EXPECTED_DIMENSION_DISTRIBUTION)
    )
    if unknown:
        raise EvaluationError(f"出现未知维度：{unknown}")

    missing_chunks = [
        question.question_id
        for question in questions
        if question.dimension != _DIMENSION_WITHOUT_CHUNKS
        and not question.expected_chunk_ids
        and question.annotation_status != _STATUS_EVIDENCE_NOT_INDEXED
    ]
    if missing_chunks:
        raise EvaluationError(
            f"以下可回答题缺少 expected_chunk_ids：{missing_chunks}。"
            "请先完成 pooling 标注；若证据确实未被索引覆盖，"
            f"请把 chunk_annotation_status 标为 {_STATUS_EVIDENCE_NOT_INDEXED}。"
        )

    if require_full_distribution:
        actual = summarize_dimensions(questions)
        if actual != EXPECTED_DIMENSION_DISTRIBUTION:
            raise EvaluationError(
                f"维度分布不符合 PLAN §6.2：期望 "
                f"{EXPECTED_DIMENSION_DISTRIBUTION}，实际 {actual}"
            )
