"""倒数排名融合（Reciprocal Rank Fusion, RRF）。

职责：只用各路排名、不用原始分数，把多路召回合并成一份排序列表。

在分层中的位置：能力层 retrieval 的融合实现，实现 `BaseFusion` 契约。

设计要点：
- **公式**：`score(d) = Σ weight_i / (k + rank_i(d))`，k 默认 60。
- **为什么用 RRF 而不是加权分数融合**：稠密余弦相似度与稀疏 lexical weight
  的分数量纲完全不同。直接加权求和需要先做归一化，而归一化参数本身难以
  调优 —— 调一个参数往往让另一个维度的效果变差。RRF 只用排名，天然免疫
  量纲问题。k=60 是原论文的经验值：k 越大，靠后结果衰减越慢，融合越接近
  「各路均摊」；k 越小，头部结果主导越明显。
- **为什么保留每路权重**：阶段 5 接入图谱后，图谱一路质量可能低于向量路，
  需要能整体调低其影响。权重默认 1.0，不改变当前两路的相对关系。
- **同一 chunk 在多路命中时分数相加**：这是 RRF 的核心信号。两路都认为
  相关的结果，应该排在只有一路支持的结果之前。保留首次命中的对象，
  是因为各路的文本与元数据相同，重复构造没有收益。

权衡：丢弃了分数的绝对信息 —— 当某一路整体质量明显更高时，RRF 无法体现。
遇到这种场景应改用加权分数融合（本项目通过调高该路权重近似处理）。
"""

from collections.abc import Mapping
from dataclasses import replace

from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.retrieval.fusion.base import BaseFusion


class ReciprocalRankFusion(BaseFusion):
    """倒数排名融合。"""

    def __init__(
        self,
        *,
        k: int = 60,
        weights: Mapping[RecallSource, float] | None = None,
    ) -> None:
        """初始化。

        Args:
            k: RRF 平滑常数，必须大于 0。默认 60（原论文经验值）。
            weights: 每路权重。未配置的来源使用 1.0；权重必须非负。
        """
        if k <= 0:
            raise ValueError("RRF 的 k 必须大于 0")
        self._k = k
        self._weights: dict[RecallSource, float] = {}
        for source, weight in (weights or {}).items():
            if weight < 0:
                raise ValueError(f"RRF 权重不能为负：{source}={weight}")
            self._weights[source] = weight

    @property
    def k(self) -> int:
        """平滑常数，供测试与报告读取。"""
        return self._k

    def fuse(
        self,
        results: Mapping[RecallSource, list[RetrievedChunk]],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """融合多路召回结果。

        Args:
            results: 各路召回结果。空列表或缺失的 key 自动跳过。
            top_k: 返回数量上限。

        Returns:
            按 RRF 分数降序的候选列表。分数相同时按 chunk_id 排序，
            保证同样输入每次得到同样输出（否则评测指标会随机抖动）。
        """
        if top_k <= 0:
            return []

        scores: dict[str, float] = {}
        first_seen: dict[str, RetrievedChunk] = {}
        for source, chunks in results.items():
            weight = self._weights.get(source, 1.0)
            if weight == 0.0:
                # 权重为 0 表示「这一路不参与融合」，但仍要保留在结果里吗？
                # 不保留：权重 0 的唯一语义就是屏蔽该路，否则调权会被误解。
                continue
            for position, chunk in enumerate(chunks, start=1):
                rank = chunk.rank if chunk.rank > 0 else position
                scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (
                    weight / (self._k + rank)
                )
                first_seen.setdefault(chunk.chunk_id, chunk)

        ordered_ids = sorted(
            scores,
            key=lambda chunk_id: (-scores[chunk_id], chunk_id),
        )[:top_k]
        return [
            _with_fused_score(first_seen[chunk_id], scores[chunk_id], rank)
            for rank, chunk_id in enumerate(ordered_ids, start=1)
        ]


def _with_fused_score(
    chunk: RetrievedChunk,
    score: float,
    rank: int,
) -> RetrievedChunk:
    """把融合分数与最终名次写回候选对象。

    用 `dataclasses.replace` 而不是原地修改：`RetrievedChunk` 是冻结对象，
    冻结保证融合不会意外篡改某一路的原始召回结果，调试时仍能对照分路数据。
    """
    return replace(chunk, score=score, rank=rank)
