"""精排器的单元测试。

覆盖重点：空对象透传、cross-encoder 排序与分数写回、异常归一化。
不加载真实模型，保证单测秒级完成。
"""

from pathlib import Path

import pytest

from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.exceptions import RerankError
from shopkeeper_brain.rerank.bge_reranker import BgeReranker
from shopkeeper_brain.rerank.noop import NoopReranker


def make_chunk(chunk_id: str, text: str) -> RetrievedChunk:
    """构造一条候选。"""
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=0.5,
        source=RecallSource.DENSE,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id="doc-1",
            chunk_index=0,
            file_name="manual.pdf",
            page_no=1,
        ),
        rank=1,
    )


def test_noop_reranker_preserves_order_and_truncates() -> None:
    """关闭精排时只截断，不改变融合顺序。"""
    chunks = [make_chunk("a", "A"), make_chunk("b", "B"), make_chunk("c", "C")]

    result = NoopReranker().rerank("问题", chunks, top_k=2)

    assert [chunk.chunk_id for chunk in result] == ["a", "b"]
    assert NoopReranker().rerank("问题", chunks, top_k=0) == []


def test_bge_reranker_sorts_and_writes_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    """精排分数应写回 score/rank，来源保持不变。"""
    chunks = [
        make_chunk("a", "A"),
        make_chunk("b", "B"),
        make_chunk("c", "C"),
    ]

    class FakeModel:
        def compute_score(self, pairs: list[list[str]], *, normalize: bool) -> list:
            assert normalize is True
            assert pairs == [["问题", "A"], ["问题", "B"], ["问题", "C"]]
            return [0.1, 0.9, 0.5]

    reranker = BgeReranker(
        model_id="fake",
        hf_home=Path("/tmp"),
    )
    monkeypatch.setattr(reranker, "_ensure_model", lambda: FakeModel())

    result = reranker.rerank("问题", chunks, top_k=2)

    assert [chunk.chunk_id for chunk in result] == ["b", "c"]
    assert [chunk.score for chunk in result] == [0.9, 0.5]
    assert [chunk.rank for chunk in result] == [1, 2]
    assert all(chunk.source is RecallSource.DENSE for chunk in result)


def test_bge_reranker_wraps_inference_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """推理异常必须转成 RerankError，编排层才能统一降级。"""
    chunks = [make_chunk("a", "A")]

    class FailingModel:
        def compute_score(self, pairs: list[list[str]], *, normalize: bool) -> list:
            raise RuntimeError("MPS 崩了")

    reranker = BgeReranker(model_id="fake", hf_home=Path("/tmp"))
    monkeypatch.setattr(reranker, "_ensure_model", lambda: FailingModel())

    with pytest.raises(RerankError, match="精排推理失败"):
        reranker.rerank("问题", chunks, top_k=1)


def test_bge_reranker_rejects_mismatched_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模型返回的分数数量与候选数不一致时，宁可报错也不能错配。"""
    chunks = [make_chunk("a", "A"), make_chunk("b", "B")]

    class BadModel:
        def compute_score(self, pairs: list[list[str]], *, normalize: bool) -> list:
            return [0.5]

    reranker = BgeReranker(model_id="fake", hf_home=Path("/tmp"))
    monkeypatch.setattr(reranker, "_ensure_model", lambda: BadModel())

    with pytest.raises(RerankError, match="数量与候选数量不一致"):
        reranker.rerank("问题", chunks, top_k=2)


def test_bge_reranker_blank_query_skips_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """空白查询无法打分，直接截断返回，避免无意义推理。"""
    chunks = [make_chunk("a", "A"), make_chunk("b", "B")]
    reranker = BgeReranker(model_id="fake", hf_home=Path("/tmp"))
    monkeypatch.setattr(
        reranker,
        "_ensure_model",
        lambda: pytest.fail("空白查询不应加载模型"),
    )

    assert [chunk.chunk_id for chunk in reranker.rerank("  ", chunks, top_k=1)] == ["a"]
