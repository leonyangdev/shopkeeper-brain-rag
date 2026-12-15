"""统一检索、评测与调试所使用的候选数量。

职责：把入口参数解析成一次请求的各路召回、融合、精排和上下文上限。
在分层中的位置：编排层，在装配流水线之前确定预算，算法只接收对应的整数。
设计要点：调试页的 top_k 历来会覆盖三路，评测脚本的同名参数仅覆盖稠密路
和输出深度。开关指纹相同时也可能产生两组名次，所以要记录真正执行的预算。
"""

from __future__ import annotations

from dataclasses import dataclass

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.ablation import AblationConfig


@dataclass(frozen=True)
class RetrievalBudget:
    """一次请求的基础上限，供流水线与报告共用。

    召回结果可能少于上限。开启动态候选扩展时，融合和精排还可能按问题
    增加候选，因此名次分析仍应读取阶段事件中的实际切片 ID。
    """

    dense_top_k: int
    sparse_top_k: int
    graph_top_k: int
    fusion_top_k: int
    rerank_candidate_top_k: int
    rerank_output_top_k: int
    context_top_k: int

    @classmethod
    def for_query(
        cls,
        settings: Settings,
        ablation: AblationConfig,
        *,
        uniform_top_k: int | None = None,
    ) -> RetrievalBudget:
        """按服务配置分配候选，保留调试接口原有的统一深度模式。

        Args:
            settings: 各路上限和生成上下文配置。
            ablation: 关闭精排时，生成阶段允许读取更多未排序原文。
            uniform_top_k: 调试时覆盖所有路的正整数。正常问答省略该参数。

        Returns:
            问答预算。增加召回数量不会主动扩大生成上下文。

        Raises:
            无。入口负责校验用户输入。
        """
        return cls(
            dense_top_k=uniform_top_k or settings.dense_top_k,
            sparse_top_k=uniform_top_k or settings.sparse_top_k,
            graph_top_k=uniform_top_k or settings.graph_top_k,
            fusion_top_k=max(settings.fusion_top_k, uniform_top_k or 0),
            rerank_candidate_top_k=settings.rerank_candidate_top_k,
            rerank_output_top_k=max(settings.rerank_output_top_k, uniform_top_k or 0),
            context_top_k=(
                settings.rerank_top_k
                if ablation.enable_rerank
                else settings.generation_context_top_k
            ),
        )

    @classmethod
    def for_evaluation(cls, settings: Settings, top_k: int) -> RetrievalBudget:
        """复用检索评测的深度约定，便于从调试页复查同一段原文的名次。

        Args:
            settings: 提供稀疏、图谱、融合、精排与上下文的独立预算。
            top_k: 脚本的 --top-k，决定稠密深度与要保存的榜单深度。

        Returns:
            评测预算。开关改变时仍固定上下文大小，避免仅靠多给原文提高分数。

        Raises:
            无。入口负责校验用户输入。
        """
        return cls(
            dense_top_k=max(1, top_k),
            sparse_top_k=settings.sparse_top_k,
            graph_top_k=settings.graph_top_k,
            fusion_top_k=settings.fusion_top_k,
            rerank_candidate_top_k=settings.rerank_candidate_top_k,
            rerank_output_top_k=max(settings.rerank_output_top_k, top_k),
            context_top_k=settings.rerank_top_k,
        )
