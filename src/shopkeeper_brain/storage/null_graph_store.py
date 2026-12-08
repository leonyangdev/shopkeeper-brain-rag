"""知识图谱存储的空对象实现。

职责：作为阶段 1~4 的默认实现，让业务代码在没有图谱时也能正常运行。

在分层中的位置：能力层 storage 的具体实现。

设计要点：
- **空对象模式（Null Object）而非 if 判断**：
  若在 pipeline 里写 `if settings.neo4j_enabled: graph_store.xxx()`，
  阶段 5 接入图谱时每个调用点都要改，且这些分支几乎不会被测试覆盖。
  空对象把「有 / 无图谱」的差异收敛到工厂一处，业务代码永远直接调用。
- 所有方法返回空值而不抛异常：图谱是增强能力，缺失时应当降级运行，
  而不是让整个检索链失败。数据库不可用同理 —— 降级为纯向量检索，
  用户仍然能拿到答案。

阶段 5 启用方式：`NEO4J_ENABLED=true` 后工厂改为返回 `Neo4jGraphStore`，
本类保留用于测试与降级。
"""

from shopkeeper_brain.core.graph import Entity, Relation
from shopkeeper_brain.core.retrieval import GraphPath, GraphPathPreference
from shopkeeper_brain.storage.graph_base import BaseGraphStore


class NullGraphStore(BaseGraphStore):
    """不做任何事的图存储。

    阶段 1~4 的默认实现。所有写入被丢弃，所有查询返回空。
    """

    def upsert_entities(self, entities: list[Entity]) -> None:
        """丢弃实体写入。"""
        return None

    def upsert_relations(self, relations: list[Relation]) -> None:
        """丢弃关系写入。"""
        return None

    def query_neighbors(
        self,
        entity_ids: list[str],
        hops: int = 1,
        limit: int = 50,
        *,
        preference: GraphPathPreference | None = None,
    ) -> list[GraphPath]:
        """始终返回空列表，表示没有任何图谱上下文。"""
        return []

    def list_entity_names(self, limit: int = 5000) -> list[tuple[str, str]]:
        """空图谱没有任何实体。"""
        return []

    def delete_by_document(self, doc_id: str) -> None:
        """无图谱数据可删。"""
        return None

    def health_check(self) -> bool:
        """空实现始终「健康」。

        返回 True 而不是 False，是为了让健康检查端点不会因为「未启用图谱」
        而报告服务异常 —— 未启用不等于故障。
        """
        return True

    def close(self) -> None:
        """无连接需要释放。"""
        return None
