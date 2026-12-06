"""倒数排名融合（RRF）的单元测试。

覆盖重点：公式、权重、跨路去重、空路降级、确定性排序。
这些性质决定消融实验里 B→C 的差值能否归因到融合本身。
"""

import pytest

from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.retrieval.fusion.reciprocal_rank_fusion import (
    ReciprocalRankFusion,
)


def make_chunk(chunk_id: str, source: RecallSource, rank: int) -> RetrievedChunk:
    """构造一条带名次的召回结果。"""
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=f"{chunk_id} 的内容",
        score=1.0,
        source=source,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id="doc-1",
            chunk_index=0,
            file_name="manual.pdf",
            page_no=1,
        ),
        rank=rank,
    )


def test_rrf_sums_scores_for_chunks_hit_by_multiple_sources() -> None:
    """两路都命中的 chunk 应排在只有一路命中的 chunk 之前。"""
    fusion = ReciprocalRankFusion(k=60)
    results = {
        RecallSource.DENSE: [
            make_chunk("a", RecallSource.DENSE, 1),
            make_chunk("b", RecallSource.DENSE, 2),
        ],
        RecallSource.SPARSE: [
            make_chunk("b", RecallSource.SPARSE, 1),
            make_chunk("c", RecallSource.SPARSE, 2),
        ],
    }

    fused = fusion.fuse(results, top_k=3)

    assert [chunk.chunk_id for chunk in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)
    assert fused[2].score == pytest.approx(1 / 62)
    # 名次被重写为融合后的名次，下游无需再次编号。
    assert [chunk.rank for chunk in fused] == [1, 2, 3]


def test_rrf_weights_change_route_influence() -> None:
    """稠密权重更高时，稠密第一名应压过稀疏第一名。"""
    fusion = ReciprocalRankFusion(
        k=60,
        weights={RecallSource.DENSE: 2.0, RecallSource.SPARSE: 1.0},
    )
    results = {
        RecallSource.DENSE: [make_chunk("dense", RecallSource.DENSE, 1)],
        RecallSource.SPARSE: [make_chunk("sparse", RecallSource.SPARSE, 1)],
    }

    fused = fusion.fuse(results, top_k=2)

    assert [chunk.chunk_id for chunk in fused] == ["dense", "sparse"]
    assert fused[0].score > fused[1].score


def test_rrf_zero_weight_excludes_source() -> None:
    """权重为 0 的召回源不参与融合。"""
    fusion = ReciprocalRankFusion(
        k=60,
        weights={RecallSource.SPARSE: 0.0},
    )
    results = {
        RecallSource.DENSE: [make_chunk("dense", RecallSource.DENSE, 1)],
        RecallSource.SPARSE: [make_chunk("sparse", RecallSource.SPARSE, 1)],
    }

    fused = fusion.fuse(results, top_k=10)

    assert [chunk.chunk_id for chunk in fused] == ["dense"]


def test_rrf_skips_empty_routes() -> None:
    """某一路为空时不应报错，也不应影响另一路排序。"""
    fusion = ReciprocalRankFusion(k=60)
    fused = fusion.fuse(
        {
            RecallSource.DENSE: [
                make_chunk("a", RecallSource.DENSE, 1),
                make_chunk("b", RecallSource.DENSE, 2),
            ],
            RecallSource.SPARSE: [],
        },
        top_k=10,
    )

    assert [chunk.chunk_id for chunk in fused] == ["a", "b"]


def test_rrf_truncates_to_top_k() -> None:
    """返回数量不得超过 top_k。"""
    fusion = ReciprocalRankFusion(k=60)
    results = {
        RecallSource.DENSE: [
            make_chunk(f"c{index}", RecallSource.DENSE, index + 1) for index in range(5)
        ]
    }

    assert len(fusion.fuse(results, top_k=2)) == 2


def test_rrf_ties_are_deterministic() -> None:
    """同分时按 chunk_id 排序，保证评测可复现。"""
    fusion = ReciprocalRankFusion(k=60)
    results = {
        RecallSource.DENSE: [
            make_chunk("z", RecallSource.DENSE, 1),
            make_chunk("a", RecallSource.DENSE, 1),
        ]
    }

    first = [chunk.chunk_id for chunk in fusion.fuse(results, top_k=2)]
    second = [chunk.chunk_id for chunk in fusion.fuse(results, top_k=2)]

    assert first == second == ["a", "z"]


def test_rrf_rejects_invalid_parameters() -> None:
    """k 必须为正，权重不能为负。"""
    with pytest.raises(ValueError):
        ReciprocalRankFusion(k=0)
    with pytest.raises(ValueError):
        ReciprocalRankFusion(weights={RecallSource.DENSE: -1.0})
