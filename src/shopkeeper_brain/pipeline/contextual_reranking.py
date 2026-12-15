"""为精排临时还原手册段落的语境。

职责：压缩排版标记，补充手册型号、当前小节和有原文出处的图实体。
在分层中的位置：检索生成流水线的编排层，只通过 BaseReranker 请求相关性分数。
设计要点：标题和图实体可以帮助打分，但不能充当引文。这里保留原始候选，
仅从模型结果取回分数与名次，防止辅助文字进入生成、引用或下一轮证据检查。
"""

import json
import re
from dataclasses import replace
from html import unescape

from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.rerank.base import BaseReranker

_IMAGE_LINK = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
# 手册里用尖括号表示按钮和命令提示符，不能用 <.*?> 统一删除。
_TABLE_MARKUP = re.compile(
    r"</?(?:table|thead|tbody|tfoot|tr|th|td|img|br)\b[^>]*>", re.IGNORECASE
)


def _manual_name(chunk: RetrievedChunk) -> str:
    """优先保留合并文档的所有适用型号，旧索引无此字段时才使用文件名。"""
    try:
        models = json.loads(chunk.metadata.extra.get("product_models", "[]"))
    except (ValueError, TypeError):
        models = []
    if isinstance(models, list) and models and all(isinstance(m, str) for m in models):
        return " / ".join(models)
    return chunk.metadata.file_name.removesuffix(".pdf")


def _passage(chunk: RetrievedChunk) -> str:
    """把截断预算留给正文。长图片地址与表格标签会挤掉真正的操作步骤。"""
    body = _IMAGE_LINK.sub(r"\1", chunk.text)
    body = _TABLE_MARKUP.sub(" ", body)
    body = " ".join(unescape(body).split())
    # OCR 可能把上一节的一整句话当作父标题，取叶子标题可减少误导。
    heading = chunk.metadata.heading_path.rsplit(" > ", 1)[-1].strip()
    # 型号单独列出，故障等节点只取最后一段可读名称，避免重复型号影响分数。
    terms = dict.fromkeys(node.rsplit(":", 1)[-1] for node in chunk.grounded_entity_ids)
    parts = (_manual_name(chunk), heading, " ".join(terms), body)
    return "\n".join(part for part in parts if part)


def rerank_in_context(
    reranker: BaseReranker,
    query: str,
    candidates: list[RetrievedChunk],
    *,
    top_k: int,
) -> list[RetrievedChunk]:
    """为一次整题或子问题精排构造独立的打分副本，丢弃副本中的附加文字。

    Args:
        reranker: 当前流水线注入的精排器。
        query: 用户问题或待验证的子问题。
        candidates: 融合、补全后的候选，可能含需共同阅读的表格。
        top_k: 由调用方决定的返回上限，保持原有排序预算。

    Returns:
        按模型顺序排列的输入切片，仅分数和排名变化。

    Raises:
        RerankError: 模型加载或推理失败，交给流水线沿原有路径降级。
    """
    originals = {chunk.chunk_id: chunk for chunk in candidates}
    passages = [replace(chunk, text=_passage(chunk)) for chunk in candidates]
    ranked = reranker.rerank(query, passages, top_k=top_k)
    return [
        replace(originals[item.chunk_id], score=item.score, rank=item.rank)
        for item in ranked
    ]
