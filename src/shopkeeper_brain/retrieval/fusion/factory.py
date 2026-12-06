"""融合工厂。

职责：按配置产出融合实现，是「配置 → 融合算法」的唯一决策点。

在分层中的位置：能力层 retrieval 的装配点。编排层只拿到 `BaseFusion`。

设计要点：
- 当前只有 RRF 一种实现，但保留工厂而不是在脚本里直接 new：阶段 5 之后
  可能需要「图谱权重更高」或「学习型融合」，切换实现只改这里。
- 权重从 `settings` 读取而不是写死在 RRF 默认值里，实验调权才不需要改代码。
"""

from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.retrieval.fusion.base import BaseFusion
from shopkeeper_brain.retrieval.fusion.reciprocal_rank_fusion import (
    ReciprocalRankFusion,
)


def build_fusion(settings: Settings | None = None) -> BaseFusion:
    """构造融合实现。

    Args:
        settings: 配置。省略时使用全局单例。

    Returns:
        默认的 RRF 融合器，权重来自配置。
    """
    resolved = settings or get_settings()
    return ReciprocalRankFusion(
        k=resolved.rrf_k,
        weights={
            RecallSource.DENSE: resolved.rrf_weight_dense,
            RecallSource.SPARSE: resolved.rrf_weight_sparse,
            RecallSource.GRAPH: resolved.rrf_weight_graph,
        },
    )
