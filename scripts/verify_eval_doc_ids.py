"""校验文档 ID 算法能否复现评测集的 expected_doc_ids。

职责：把「评测集里的 doc_id」与「索引流水线将生成的 doc_id」对齐这件事
      变成一个可执行的断言，而不是靠人工抽查。

用法：
    # 核对评测集 expected_doc_ids 与索引流水线生成的 doc_id 是否逐份一致
    uv run python scripts/verify_eval_doc_ids.py

为什么必须做成脚本：
阶段 2 的 Recall / MRR 依赖 chunk 级标注，而 chunk 级标注依赖 doc_id 对齐。
如果 doc_id 生成规则有偏差，评测指标会整体偏低，且表现为「检索效果差」，
与真正的原因（ID 不一致）相距很远。提前用脚本卡住这个问题，成本最低。
"""

import json
import sys
from pathlib import Path

import pymupdf

from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.utils.hashing import evaluation_source_doc_id
from shopkeeper_brain.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


def load_expected_mapping(eval_path: Path) -> dict[str, str]:
    """从评测集提取「文件名 → doc_id」映射。

    评测集只保存 `expected_evidence` 里出现的文件，因此这里得到的是
    被引用到的文档子集，通常等于全部语料。

    Args:
        eval_path: 评测集路径。

    Returns:
        文件名到 doc_id 的映射。
    """
    mapping: dict[str, str] = {}
    with eval_path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            for evidence in row.get("expected_evidence", []):
                file_name = evidence.get("file_name")
                document_id = evidence.get("document_id")
                if file_name and document_id:
                    mapping[file_name] = document_id
    return mapping


def read_page_texts(pdf_path: Path) -> list[str]:
    """按页提取文本。

    必须用 `sort=False`：这是评测集生成时的口径，改成 True 会改变
    文本顺序进而改变内容哈希，导致 doc_id 全部失配。

    Args:
        pdf_path: PDF 路径。

    Returns:
        按页顺序排列的文本列表。
    """
    with pymupdf.open(pdf_path) as document:
        return [page.get_text(sort=False) for page in document]


def main() -> int:
    """入口。

    Returns:
        进程退出码，0 表示全部匹配。
    """
    settings = get_settings()
    configure_logging(settings.log_level)

    expected = load_expected_mapping(settings.eval_set_path)
    if not expected:
        logger.error(
            "评测集中没有可用的 expected_doc_ids", path=str(settings.eval_set_path)
        )
        return 1

    pdf_paths = sorted(settings.raw_docs_dir.glob("*.pdf"))
    if not pdf_paths:
        logger.error("语料目录中没有 PDF", path=str(settings.raw_docs_dir))
        return 1

    matched = 0
    mismatched: list[tuple[str, str, str]] = []
    uncovered: list[str] = []

    for pdf_path in pdf_paths:
        expected_id = expected.get(pdf_path.name)
        if expected_id is None:
            uncovered.append(pdf_path.name)
            continue
        actual_id = evaluation_source_doc_id(
            pdf_path.read_bytes(), read_page_texts(pdf_path)
        )
        if actual_id == expected_id:
            matched += 1
        else:
            mismatched.append((pdf_path.name, actual_id, expected_id))

    logger.info(
        "文档 ID 校验完成",
        total=len(pdf_paths),
        matched=matched,
        mismatched=len(mismatched),
        not_in_eval_set=len(uncovered),
        unique_expected_ids=len(set(expected.values())),
    )
    for file_name, actual, wanted in mismatched:
        logger.error("ID 不一致", file=file_name, generated=actual, expected=wanted)
    for file_name in uncovered:
        logger.warning("该文件未出现在评测集证据中，无法校验", file=file_name)

    return 0 if not mismatched else 1


if __name__ == "__main__":
    sys.exit(main())
