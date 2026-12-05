"""评测集黄金 chunk 标注（检索辅助 / pooling）。

职责：把 `dataset_v1.jsonl` 里的 `expected_evidence`（文档 ID + 页码 +
原文片段）映射到当前索引中的真实 `chunk_id`，产出 `retrieval_set.jsonl`。

在分层中的位置：脚本入口，同时充当组合根。

用法：
    # 全量标注：定位每题黄金 chunk，产出 retrieval_set.jsonl 与审计日志
    uv run python scripts/annotate_eval_set.py
    # 证据页码允许上下浮动 2 页，跨页段落定位更宽容
    uv run python scripts/annotate_eval_set.py --page-window 2
    # 跳过 top-20 覆盖率诊断：不加载嵌入模型，只做证据定位
    uv run python scripts/annotate_eval_set.py --skip-retrieval-audit
    # 人工复核后标记覆盖缺口：清空黄金 chunk 并写入 known_gaps.json
    uv run python scripts/annotate_eval_set.py --mark-gap q068

设计要点：
- **为什么用「文档 ID + 页码 + 原文片段」而不是人工盲标**：这是 PLAN §6.3
  的 pooling 思路。180 份证据如果全靠人翻 top-20 列表，既慢又容易看漏；
  先用证据定位到候选页，再按原文重合度排序，人只需要复核少量高分候选。
- **为什么黄金 chunk 不要求出现在 top-20 里**：黄金 chunk 是「事实上的正确
  答案所在」，不是「当前检索器碰巧找到的东西」。若只从 top-20 里选，
  检索器漏掉的段落永远无法被计入召回，Recall 会虚高。这里直接按证据定位，
  再用 top-20 做覆盖率诊断 —— 漏掉多少一眼可见。
- **为什么用字符二元组重合度而不是编辑距离**：证据片段是人工摘录，常带
  省略号与截断，而 chunk 是完整段落。编辑距离会被长度差严重惩罚；
  二元组包含率只问「证据里的字词有多少出现在 chunk 里」，更符合判定意图。
- **为什么输出保留原始字段**：`reference_answer`、`expected_facts`、`split`
  后续生成质量人工判定还要用。评测加载器只读取它认识的字段，多出来的
  字段不会造成耦合。
"""

import argparse
import json
import re
import sys
from pathlib import Path

from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.embedding.factory import get_embedder
from shopkeeper_brain.knowledge_graph.augmenter import NoopGraphAugmenter
from shopkeeper_brain.pipeline.rag import RAGPipeline
from shopkeeper_brain.retrieval.dense import DenseRetriever
from shopkeeper_brain.storage.base import BaseVectorStore
from shopkeeper_brain.storage.factory import get_vector_store
from shopkeeper_brain.utils.logging import configure_logging, get_logger, new_trace_id

logger = get_logger(__name__)

_QUERY_FIELDS = [
    "chunk_id",
    "doc_id",
    "chunk_index",
    "text",
    "file_name",
    "page_no",
    "heading_path",
]

# 证据与 chunk 的字符二元组重合度阈值。
# 0.3 的含义：证据里三成以上的相邻字对出现在 chunk 中。人工摘录常带省略号、
# 标点差异与 OCR 噪声，阈值过高会把正确段落判成未命中；过低则容易把
# 同页相邻段落误选。0.3 在样例题上能稳定选中人工标注的段落。
_DEFAULT_MIN_CONTAINMENT = 0.3

# 人工复核后确认「证据只在图片里、当前索引覆盖不到」的题号。
# 放在独立文件而不是硬编码：索引或解析升级后，这里应该被逐条清空；
# 把结论持久化，才能保证重跑标注脚本不会把缺口重新标成黄金 chunk。
_DEFAULT_GAP_FILE = Path("data/eval/annotation/known_gaps.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="评测集黄金 chunk 标注")
    parser.add_argument(
        "--set",
        dest="dataset",
        type=Path,
        default=Path("data/eval/dataset_v1.jsonl"),
        help="源评测集（含 expected_evidence）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/retrieval_set.jsonl"),
        help="输出的检索评测集",
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("data/eval/annotation/pooling_audit.jsonl"),
        help="pooling 候选与判定记录",
    )
    parser.add_argument(
        "--page-window",
        type=int,
        default=1,
        help="证据页码允许的上下浮动页数",
    )
    parser.add_argument(
        "--min-containment",
        type=float,
        default=_DEFAULT_MIN_CONTAINMENT,
        help="证据与 chunk 的最小字符二元组重合度",
    )
    parser.add_argument(
        "--skip-retrieval-audit",
        action="store_true",
        help="跳过 top-20 检索覆盖率诊断（会加载嵌入模型）",
    )
    parser.add_argument(
        "--mark-gap",
        nargs="*",
        default=[],
        metavar="QUESTION_ID",
        help="人工复核后确认「证据只存在于图片、当前索引未覆盖」的题号，"
        "这些题会被标为 evidence_not_indexed 并清空黄金 chunk",
    )
    parser.add_argument(
        "--gap-file",
        type=Path,
        default=_DEFAULT_GAP_FILE,
        help="已确认覆盖缺口的题号与原因（JSON），默认 annotation/known_gaps.json",
    )
    return parser.parse_args(argv)


def normalize(text: str) -> str:
    """去掉空白与标点，只保留文字与数字。

    中文标点、省略号、换行在人工摘录与解析文本之间差异很大，
    不归一化会把「同一段话」判成不同内容。
    """
    return re.sub(r"[\W_]+", "", text or "")


def bigrams(text: str) -> set[str]:
    """字符二元组集合。单字文本退化为单字集合。"""
    if len(text) < 2:
        return set(text)
    return {text[index : index + 2] for index in range(len(text) - 1)}


def containment(reference: str, candidate: str) -> float:
    """证据在候选文本中的二元组包含率。

    Args:
        reference: 人工摘录的证据片段。
        candidate: 待判定的 chunk 全文。

    Returns:
        0~1。证据为空时返回 0。
    """
    ref_grams = bigrams(normalize(reference))
    if not ref_grams:
        return 0.0
    return len(ref_grams & bigrams(normalize(candidate))) / len(ref_grams)


def heading_bonus(evidence_heading: str, chunk_heading: str) -> float:
    """标题一致性加分。

    标题层级可能略有差异（证据只写末级，chunk 写完整路径），
    因此比较的是「末级标题是否互相包含」，而不是严格相等。
    """
    evidence_tail = normalize(evidence_heading.split(">")[-1])
    chunk_heading_normalized = normalize(chunk_heading)
    if not evidence_tail or not chunk_heading_normalized:
        return 0.0
    return 1.0 if evidence_tail in chunk_heading_normalized else 0.0


def page_bonus(evidence_page: int | None, chunk_page: int) -> float:
    """页码一致性加分。"""
    if not evidence_page:
        return 0.0
    distance = abs(evidence_page - chunk_page)
    if distance == 0:
        return 1.0
    return 0.5 if distance == 1 else 0.0


def query_evidence_rows(
    store: BaseVectorStore,
    doc_id: str,
    page_no: int | None,
    page_window: int,
) -> list[dict]:
    """按文档与页码范围查询候选行。

    Args:
        store: 向量存储。
        doc_id: 证据所属文档。
        page_no: 证据页码。为空时查询整篇文档。
        page_window: 页码上下浮动范围。

    Returns:
        原始行列表。
    """
    clauses = [f"doc_id == {json.dumps(doc_id)}"]
    if page_no:
        clauses.append(
            f"page_no >= {max(1, page_no - page_window)} "
            f"and page_no <= {page_no + page_window}"
        )
    return store.query_rows(
        " and ".join(clauses),
        output_fields=_QUERY_FIELDS,
        limit=500,
    )


def score_candidates(
    evidence: dict,
    rows: list[dict],
) -> list[tuple[float, float, dict]]:
    """给候选行打分并排序。

    Returns:
        `(总分, 包含率, 行)` 列表，按总分降序。
    """
    scored: list[tuple[float, float, dict]] = []
    for row in rows:
        text_containment = containment(
            str(evidence.get("reference_text", "")),
            str(row.get("text", "")),
        )
        heading = heading_bonus(
            str(evidence.get("heading_path", "")),
            str(row.get("heading_path", "")),
        )
        page = page_bonus(evidence.get("page_no"), int(row.get("page_no", 0)))
        total = text_containment * 0.8 + heading * 0.1 + page * 0.1
        scored.append((total, text_containment, row))
    return sorted(scored, key=lambda item: item[0], reverse=True)


def locate_evidence_chunks(
    store: BaseVectorStore,
    evidence: dict,
    *,
    page_window: int,
    min_containment: float,
) -> tuple[list[str], list[tuple[float, float, dict]], str]:
    """把一条证据定位到 chunk。

    Returns:
        `(选中的 chunk_id 列表, 打分候选, 未命中原因)`。未命中时列表为空，
        原因用于审计输出。
    """
    doc_id = str(evidence.get("document_id", ""))
    if not doc_id:
        return [], [], "证据缺少 document_id"

    rows = query_evidence_rows(
        store,
        doc_id,
        evidence.get("page_no"),
        page_window,
    )
    if not rows:
        # 页码可能因 OCR 版面变化而偏移，退化为整篇文档按文本匹配。
        rows = query_evidence_rows(store, doc_id, None, 0)
        if not rows:
            return [], [], f"索引中找不到文档 {doc_id}"

    scored = score_candidates(evidence, rows)
    selected = [
        str(row["chunk_id"])
        for total, text_containment, row in scored[:1]
        if text_containment >= min_containment
    ]
    if not selected and evidence.get("page_no"):
        # 页码可能因印刷页码 / 物理页码差异而偏移。按页找不到时整篇再匹配一次，
        # 避免把「证据确实在文档里、只是页码标错」误判成索引缺口。
        wide_rows = query_evidence_rows(store, doc_id, None, 0)
        wide_scored = score_candidates(evidence, wide_rows)
        wide_selected = [
            str(row["chunk_id"])
            for total, text_containment, row in wide_scored[:1]
            if text_containment >= min_containment
        ]
        if wide_selected:
            return wide_selected, wide_scored[:10], ""
        scored = wide_scored or scored
    if not selected:
        best = scored[0] if scored else (0.0, 0.0, {})
        return (
            [],
            scored[:10],
            (
                f"最大包含率 {best[1]:.3f} 低于阈值 {min_containment}，"
                f"最佳候选 {best[2].get('chunk_id')}"
            ),
        )
    # 只保留最匹配的一条：短证据（一句话）通常只对应一个切片，
    # 把第二名也算黄金会把相邻但不含答案的段落算成命中，指标虚高。
    return selected, scored[:10], ""


def build_retrieval_pipeline() -> RAGPipeline:
    """装配只含检索的流水线，用于 top-20 覆盖率诊断。"""
    settings = get_settings()
    settings.apply_huggingface_env()
    embedder = get_embedder(settings)
    store = get_vector_store(settings)
    return RAGPipeline(
        retrievers={RecallSource.DENSE: DenseRetriever(embedder, store)},
        ablation=settings.to_ablation_config(),
        augmenter=NoopGraphAugmenter(),
        top_k_by_source={RecallSource.DENSE: 20},
        context_top_k=settings.rerank_top_k,
        tenant_id=settings.default_tenant_id,
    )


def _load_gap_reasons(path: Path) -> dict[str, str]:
    """读取已确认的索引覆盖缺口。

    Args:
        path: JSON 文件，格式为 `{"q068": "原因"}`。

    Returns:
        题号 → 原因。文件不存在时返回空字典，首次运行无需手工创建。
    """
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"覆盖缺口文件格式错误，应为对象：{path}")
    return {str(key): str(value) for key, value in data.items()}


def main(argv: list[str] | None = None) -> int:
    """入口。"""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    new_trace_id()
    args = parse_args(argv)

    rows = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    store = get_vector_store(settings)
    pipeline = None if args.skip_retrieval_audit else build_retrieval_pipeline()
    gap_reasons = _load_gap_reasons(args.gap_file)
    for question_id in args.mark_gap:
        gap_reasons[question_id] = "人工复核：证据仅存在于图片，当前索引未覆盖"

    audit_records: list[dict] = []
    annotated_rows: list[dict] = []
    missing_evidence: list[str] = []
    gold_counts: list[int] = []
    covered_in_top20 = 0
    total_gold = 0

    for row in rows:
        question_id = str(row["id"])
        evidence_items = row.get("expected_evidence") or []
        gold_ids: list[str] = []
        evidence_audits: list[dict] = []
        miss_reasons: list[str] = []

        for evidence in evidence_items:
            selected, candidates, miss_reason = locate_evidence_chunks(
                store,
                evidence,
                page_window=args.page_window,
                min_containment=args.min_containment,
            )
            for chunk_id in selected:
                if chunk_id not in gold_ids:
                    gold_ids.append(chunk_id)
            if miss_reason:
                missing_evidence.append(f"{question_id}: {miss_reason}")
                miss_reasons.append(miss_reason)
            evidence_audits.append(
                {
                    "file_name": evidence.get("file_name"),
                    "page_no": evidence.get("page_no"),
                    "heading_path": evidence.get("heading_path"),
                    "reference_text": evidence.get("reference_text"),
                    "selected": selected,
                    "miss_reason": miss_reason,
                    "candidates": [
                        {
                            "chunk_id": row_data.get("chunk_id"),
                            "page_no": row_data.get("page_no"),
                            "heading_path": row_data.get("heading_path"),
                            "score": round(total, 4),
                            "containment": round(text_containment, 4),
                        }
                        for total, text_containment, row_data in candidates
                    ],
                }
            )

        if question_id in gap_reasons:
            # 人工复核结论优先于自动匹配：证据在图片里，文本切片只是
            # 「看起来像」，标成黄金会让指标虚高。
            gold_ids = []
            miss_reasons.append(gap_reasons[question_id])

        retrieval_top20: list[str] = []
        if pipeline is not None:
            retrieval_top20 = list(
                pipeline.retrieve(str(row["question"])).ranked_chunk_ids[:20]
            )
            hits = len(set(gold_ids) & set(retrieval_top20))
            covered_in_top20 += hits
            total_gold += len(gold_ids)

        gold_counts.append(len(gold_ids))
        audit_records.append(
            {
                "id": question_id,
                "question": row["question"],
                "dimension": row["dimension"],
                "expected_chunk_ids": gold_ids,
                "evidence": evidence_audits,
                "retrieval_top20": retrieval_top20,
                "gold_in_top20": sorted(set(gold_ids) & set(retrieval_top20)),
            }
        )

        annotated = dict(row)
        annotated["expected_chunk_ids"] = gold_ids
        if gold_ids:
            annotation_status = "auto_evidence_match"
        elif evidence_items:
            # 证据在 PDF 里存在，但当前解析没有覆盖到。不能伪造黄金 chunk，
            # 否则会把「索引缺口」误记成「检索命中」。
            annotation_status = "evidence_not_indexed"
        else:
            annotation_status = "not_applicable"
        annotated["chunk_annotation_status"] = annotation_status
        annotated["annotation_method"] = "evidence_doc_page_text_containment"
        if miss_reasons:
            annotated["annotation_gap"] = "；".join(miss_reasons)
        annotated_rows.append(annotated)

        logger.info(
            "标注完成",
            question_id=question_id,
            dimension=row["dimension"],
            evidence=len(evidence_items),
            gold=len(gold_ids),
            in_top20=len(set(gold_ids) & set(retrieval_top20)),
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as sink:
        for annotated in annotated_rows:
            sink.write(json.dumps(annotated, ensure_ascii=False) + "\n")

    args.audit.parent.mkdir(parents=True, exist_ok=True)
    with args.audit.open("w", encoding="utf-8") as sink:
        for record in audit_records:
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")

    with_evidence = [count for count in gold_counts if count > 0]
    print(f"\n标注完成：{len(rows)} 题，{len(with_evidence)} 题有黄金 chunk")
    print(
        f"平均黄金 chunk：{sum(gold_counts) / len(gold_counts):.2f}"
        if gold_counts
        else "无可统计题目"
    )
    if pipeline is not None and total_gold:
        print(
            f"黄金 chunk 在 top-20 中的覆盖率："
            f"{covered_in_top20}/{total_gold} = {covered_in_top20 / total_gold:.1%}"
        )
    if missing_evidence:
        print(f"\n未定位到的证据 {len(missing_evidence)} 条：")
        for item in missing_evidence:
            print(f"  - {item}")
    print(f"\n评测集：{args.output}")
    print(f"审计记录：{args.audit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
