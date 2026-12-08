"""查询期实体链接。

职责：把用户问题映射成图谱实体 ID，供图谱召回从这些节点出发做多跳查询。

在分层中的位置：能力层 knowledge_graph。它只依赖 `BaseGraphStore` 抽象，
不依赖 Neo4j，也不调用 LLM —— 实体链接必须在毫秒级完成，放在召回链路里
调模型会让图谱召回的延迟不可接受。

设计要点：
- **为什么完全不用 LLM**：实体链接是「字符串 → 稳定 ID」的确定性问题。
  用 LLM 做匹配会引入不可复现的结果，同一问题两次检索可能链接到不同
  实体，图谱召回指标会随之抖动。正则 + 名称匹配虽然朴素，但可解释、
  可测试、零成本。
- **为什么型号与故障码都生成候选而不是先判断类型**：`G540` 既像型号也像
  故障码，单靠正则无法可靠区分。同时生成 `Product:g540` 与
  `Fault:<型号>:g540`，不存在的节点在查询里自然不会产生路径 ——
  用图本身来消歧，比在代码里写一套脆弱的启发式规则更可靠。
- **为什么名称匹配要按长度降序做最长匹配**：图谱里可能同时存在
  「内存」与「内存条」。若短名先命中，会把「安装内存条」链接到「内存」，
  丢掉更具体的节点。先匹配长名并跳过被长名包含的短名，只保留最具体的一个。
- **为什么故障码名称匹配要按问题中的型号过滤**：`E4` 在 G540 与 S520 下
  都有节点。问题明确提到 G540 时，把 S520 的 E4 也链接进来会引入无关
  文档，污染多跳召回。没有提到型号时才放开，由关系链自行判断。
"""

from __future__ import annotations

import re

from shopkeeper_brain.knowledge_graph.model_tokens import (
    compact,
    fault_candidates,
    model_candidates,
)
from shopkeeper_brain.knowledge_graph.schema import EntityType, build_entity_id
from shopkeeper_brain.storage.graph_base import BaseGraphStore


class EntityLinker:
    """基于正则与图谱名称的实体链接器。"""

    def __init__(
        self,
        graph_store: BaseGraphStore,
        *,
        max_entity_names: int = 5000,
        max_candidates: int = 64,
        expand_families: bool = False,
    ) -> None:
        """初始化。

        Args:
            graph_store: 图存储，用于读取实体名称表。
            max_entity_names: 单次读取的实体名称上限。当前语料只有数百个
                实体，全量拉取的延迟可以忽略。
            max_candidates: 单次链接返回的候选 ID 上限，防止超长问题把
                一次多跳查询放大成上百个起点。
            expand_families: 允许把问题中显式出现的系列名展开为子型号。
        """
        self._graph_store = graph_store
        self._max_entity_names = max_entity_names
        self._max_candidates = max_candidates
        self._expand_families = expand_families

    def link(self, query: str) -> list[str]:
        """把问题映射成实体 ID 候选列表。

        Args:
            query: 用户问题。空白问题返回空列表。

        Returns:
            去重后的实体 ID 列表，保持「型号 → 故障码 → 名称匹配」的
            产出顺序，便于日志排查链接来源。
        """
        if not query.strip():
            return []

        models = model_candidates(query)
        model_keys = {model.casefold() for model in models}
        candidates: list[str] = []
        seen: set[str] = set()

        def add(entity_id: str) -> None:
            if entity_id and entity_id not in seen:
                seen.add(entity_id)
                candidates.append(entity_id)

        for model in models:
            add(build_entity_id(EntityType.PRODUCT, model))

        for code in fault_candidates(query):
            # 像型号的 token 不再生成故障候选：`LA2608` 会同时匹配故障码正则，
            # 生成 `Fault:la2608:la2608` 这类不存在的 ID。真实故障码即使
            # 形似型号（如 E401），也会被下面的名称匹配命中，不会漏。
            if code.casefold() in model_keys:
                continue
            # 没有型号时尝试不带作用域的 ID：文字型故障与旧数据可能用它。
            for scope in models or (None,):
                try:
                    add(
                        build_entity_id(
                            EntityType.FAULT,
                            code,
                            product_model=scope,
                        )
                    )
                except ValueError:
                    continue

        for entity_id, _name in self._match_entity_names(query, models):
            add(entity_id)

        return candidates[: self._max_candidates]

    def _match_entity_names(
        self,
        query: str,
        models: list[str],
    ) -> list[tuple[str, str]]:
        """用图谱中的实体名做最长匹配。

        Args:
            query: 用户问题。
            models: 问题中识别出的型号，用于过滤故障码的作用域。

        Returns:
            命中的 `(entity_id, name)`，按名称长度降序。
        """
        pairs = self._graph_store.list_entity_names(limit=self._max_entity_names)
        if not pairs:
            return []

        compact_query = compact(query)
        families = (
            tuple(
                family.casefold()
                for family in re.findall(r"([A-Za-z]+\d+)\s*系列", query)
            )
            if self._expand_families
            else ()
        )
        sorted_pairs = sorted(pairs, key=lambda pair: len(pair[1]), reverse=True)
        matched_names: list[str] = []
        matched: list[tuple[str, str]] = []
        for entity_id, name in sorted_pairs:
            compact_name = compact(name)
            if len(compact_name) < 2:
                continue
            # 旧图的「UT71系列」可能是孤立节点。只在用户显式说「系列」时
            # 展开字母后缀型号，避免普通查询把 UT71D 和 UT71E 混用。
            member = entity_id.startswith("Product:") and any(
                re.fullmatch(re.escape(family) + r"[a-z]+(?:-[a-z-]+)?", compact_name)
                for family in families
            )
            if compact_name not in compact_query and not member:
                continue
            # 最长匹配：`内存条` 命中后不再把 `内存` 也链接进来。
            if any(
                compact_name in compact(other) and compact_name != compact(other)
                for other in matched_names
            ):
                continue
            if not _scope_allowed(entity_id, models):
                continue
            matched_names.append(name)
            matched.append((entity_id, name))
        return matched


def _scope_allowed(entity_id: str, models: list[str]) -> bool:
    """故障码实体的作用域是否与问题中的型号一致。

    非故障实体一律允许；问题没有型号时也允许（无法消歧）。
    """
    if not models or not entity_id.startswith(f"{EntityType.FAULT.value}:"):
        return True
    normalized_models = {compact(model) for model in models}
    parts = entity_id.split(":")
    # `Fault:{型号}:{故障码}` 有三段；`Fault:{文字故障}` 只有两段，属于共享实体。
    if len(parts) < 3:
        return True
    return compact(parts[1]) in normalized_models
