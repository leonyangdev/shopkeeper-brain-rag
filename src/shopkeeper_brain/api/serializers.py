"""领域对象到 API 数据结构的转换。

职责：把 `RetrievedChunk` / `Citation` / `RAGState` 转成可直接 JSON 化的
字典，避免路由里出现一长串字段拼装。

在分层中的位置：api/ 的表示层工具。只读领域对象，不修改它们。

设计要点：
- **文本可以按需截断**：检索调试页需要看完整片段，而聊天过程中的
  `data-retrieval-trace` 只是给 Reasoning 组件展示过程，把 60 条召回
  全量塞进 SSE 会让首帧变得很重。用 `text_limit` 区分两种用途。
- **图谱关系链转成可读字符串**：阶段 4 还没有图谱，但字段从阶段 1
  就存在。提前把这个字段透传出去，阶段 5 接 Neo4j 时前端不用改。
"""

from shopkeeper_brain.api.schemas import CitationData, RetrievedChunkData
from shopkeeper_brain.core.answer import Answer, Citation
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.pipeline.rag import RAGState


def chunk_to_data(
    chunk: RetrievedChunk,
    *,
    text_limit: int | None = None,
) -> RetrievedChunkData:
    """把一条召回结果转成响应模型。"""
    metadata = chunk.metadata
    text = chunk.text
    if text_limit is not None and len(text) > text_limit:
        text = text[:text_limit] + "…"
    return RetrievedChunkData(
        chunk_id=chunk.chunk_id,
        doc_id=metadata.doc_id,
        text=text,
        score=round(float(chunk.score), 6),
        source=str(chunk.source),
        rank=chunk.rank,
        file_name=metadata.file_name,
        page_no=metadata.page_no,
        heading_path=metadata.heading_path,
        section_type=str(metadata.section_type),
        char_count=metadata.char_count,
        entity_ids=list(metadata.entity_ids),
        graph_paths=[path.as_readable() for path in (chunk.graph_paths or ())],
    )


def citation_to_data(citation: Citation) -> CitationData:
    """把引用转成响应模型。"""
    return CitationData(
        index=citation.index,
        chunk_id=citation.chunk_id,
        file_name=citation.file_name,
        page_no=citation.page_no,
        heading_path=citation.heading_path,
        snippet=citation.snippet,
    )


def answer_to_dict(answer: Answer) -> dict[str, object]:
    """把答案转成可 JSON 化的字典。

    流式协议把这份数据放进 `data-answer` 部件，前端据此判断是否拒答，
    并拿到与正文编号一一对应的结构化引用。
    """
    return {
        "text": answer.text,
        "status": str(answer.status),
        "is_refused": answer.is_refused,
        "refused_reason": answer.refused_reason,
        "trace_id": answer.trace_id,
        "citations": [
            citation_to_data(citation).model_dump() for citation in answer.citations
        ],
    }


def state_to_trace(state: RAGState, *, text_limit: int = 200) -> dict[str, object]:
    """把检索状态转成聊天过程中的结构化轨迹。

    Args:
        state: 检索完成时的状态。
        text_limit: 每条召回片段保留的字符数。聊天页只需要展示「召回了
            什么」，完整文本留给检索调试接口。
    """
    return {
        "trace_id": state.trace_id,
        "question": state.question,
        "retrieval_query": state.retrieval_query,
        "recall": {
            str(source): [
                chunk_to_data(chunk, text_limit=text_limit).model_dump()
                for chunk in chunks
            ]
            for source, chunks in state.recall_results.items()
        },
        "ranked_chunk_ids": list(state.ranked_chunk_ids),
        "contexts": [
            chunk_to_data(chunk, text_limit=text_limit).model_dump()
            for chunk in state.contexts
        ],
        "context_count": len(state.contexts),
        "graph_paths": [path.as_readable() for path in state.graph_context],
    }
