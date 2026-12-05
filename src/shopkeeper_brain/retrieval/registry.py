"""多路召回注册表。

职责：按来源注册召回实现，并行发起 N 路召回并汇总结果。

在分层中的位置：能力层 retrieval 的装配点。阶段 2 只注册稠密一路，
但接口与执行方式从第一天起就是 N 路 —— 阶段 3 增加稀疏路、
阶段 5 增加图谱路时，编排层只改「注册了哪些实现」，不改这里。

设计要点：
- **为什么并行而不是顺序调用**：稠密召回要跑本地模型 + Milvus 检索，
  稀疏召回要跑另一套向量，图谱召回要查 Neo4j。三路相互独立，
  顺序执行的总延迟是三段之和，并行则是最大值。检索是用户可感知的等待，
  这个差别值得一个线程池。
- **为什么某一路失败只记录不中断**：多路召回的价值之一就是冗余。
  图谱库挂了不应该让整个问答不可用，降级为双路仍能作答。
  只有「所有路都失败」才抛错，因为那说明系统真的不可用了。
- **为什么用 `source` 而不是位置索引做键**：并行执行完成顺序不确定，
  用位置会把结果分配给错误的路，且这类错误在单测之外很难发现。
"""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.exceptions import (
    ConfigError,
    RetrievalError,
    ShopkeeperBrainError,
)
from shopkeeper_brain.retrieval.base import BaseRetriever
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class RetrieverRegistry:
    """召回实现注册表。"""

    def __init__(self, retrievers: Mapping[RecallSource, BaseRetriever]) -> None:
        """初始化。

        Args:
            retrievers: 来源 → 召回实现。允许只注册一部分路。

        Raises:
            ConfigError: 同一个来源注册了多个实现，或实现的 `source`
                与注册键不一致（后者会导致结果被标错来源）。
        """
        registered: dict[RecallSource, BaseRetriever] = {}
        for source, retriever in retrievers.items():
            if source in registered:
                raise ConfigError(f"召回来源重复注册：{source}")
            if retriever.source is not source:
                raise ConfigError(
                    f"召回实现的来源与注册键不一致：键={source}，"
                    f"实现={retriever.source}"
                )
            registered[source] = retriever
        self._retrievers = registered

    @property
    def available_sources(self) -> list[RecallSource]:
        """已注册的召回来源，顺序与注册顺序一致。"""
        return list(self._retrievers)

    def retrieve_all(
        self,
        query: str,
        top_k_by_source: Mapping[RecallSource, int],
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
    ) -> dict[RecallSource, list[RetrievedChunk]]:
        """并行执行所有已启用的召回。

        Args:
            query: 用户问题。
            top_k_by_source: 每路返回数量。只存在于本参数中的来源会被忽略
                （说明配置要求了尚未注册的实现），并在日志中告警。
            tenant_id: 租户过滤，透传给每一路。
            expr: 额外标量过滤，透传给每一路。

        Returns:
            来源 → 候选列表。某些路失败或没有命中时对应值为空列表，
            键始终存在，调用方无需做 `in` 判断。

        Raises:
            ConfigError: 没有任何一路同时满足「已注册」与「被要求执行」。
            RetrievalError: 所有被执行的路都失败了。
        """
        requested = {
            source: top_k
            for source, top_k in top_k_by_source.items()
            if source in self._retrievers and top_k > 0
        }
        missing = sorted(
            str(source) for source in set(top_k_by_source) - set(self._retrievers)
        )
        if missing:
            logger.warning(
                "配置要求了尚未注册的召回来源，已跳过",
                sources=missing,
                available=[str(source) for source in self._retrievers],
            )
        if not requested:
            raise ConfigError(
                "没有任何已启用的召回来源。"
                f"可用：{[str(source) for source in self._retrievers]}，"
                f"要求：{[str(source) for source in top_k_by_source]}"
            )

        if len(requested) == 1:
            source, top_k = next(iter(requested.items()))
            return {source: self._retrieve_one(source, query, top_k, tenant_id, expr)}

        results = self._retrieve_parallel(requested, query, tenant_id, expr)
        # 键按注册顺序返回，便于日志与报告稳定排序。
        return {
            source: results.get(source, [])
            for source in self._retrievers
            if source in requested
        }

    def _retrieve_parallel(
        self,
        requested: Mapping[RecallSource, int],
        query: str,
        tenant_id: str | None,
        expr: str | None,
    ) -> dict[RecallSource, list[RetrievedChunk]]:
        """并行执行多路召回。"""
        results: dict[RecallSource, list[RetrievedChunk]] = {}
        failures: list[str] = []
        with ThreadPoolExecutor(max_workers=len(requested)) as executor:
            futures = {
                source: executor.submit(
                    self._retrieve_one, source, query, top_k, tenant_id, expr
                )
                for source, top_k in requested.items()
            }
            for source, future in futures.items():
                try:
                    results[source] = future.result()
                except ShopkeeperBrainError as error:
                    failures.append(f"{source}: {error}")
                    logger.warning(
                        "某一路召回失败，已降级继续",
                        source=str(source),
                        error=str(error),
                    )
                    results[source] = []
        if len(failures) == len(requested):
            raise RetrievalError(f"所有召回来源均失败：{failures}")
        return results

    def _retrieve_one(
        self,
        source: RecallSource,
        query: str,
        top_k: int,
        tenant_id: str | None,
        expr: str | None,
    ) -> list[RetrievedChunk]:
        """执行单路召回并校验返回的 `source` 标记。"""
        chunks = self._retrievers[source].retrieve(
            query,
            top_k,
            tenant_id=tenant_id,
            expr=expr,
        )
        for chunk in chunks:
            if chunk.source is not source:
                raise ConfigError(
                    f"召回实现 {source} 返回了来源为 {chunk.source} 的结果，"
                    "这会让融合与评测归因出错。"
                )
        return chunks
