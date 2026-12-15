"""Neo4j 图存储实现。

职责：实现 `BaseGraphStore` 契约，负责建约束、写入实体与关系、
多跳邻域查询以及按文档删除关系。

在分层中的位置：能力层 storage 的具体实现，由 `storage/factory.py`
按配置装配，业务代码只依赖 `BaseGraphStore`。

设计要点：
- **为什么不在构造时连接数据库**：Neo4j 未启动时 API 仍应能启动，
  `/docs`、问答、检索调试都不该因为图谱不可用而整体失败。驱动对象
  本身很轻，真正建连发生在第一次执行语句时，因此构造保持惰性。
- **为什么用真实关系类型而不是统一的 `RELATED` + 属性**：
  关系类型来自封闭枚举（见 `knowledge_graph/schema.py`），不存在
  用户输入拼接的风险。用真实类型后，Cypher 与 Neo4j Browser 都能
  直接读懂 `-[:HAS_FAULT]->`，排查多跳问题时不需要再查属性表。
- **为什么查询分正反两路而不是无向遍历**：无向遍历返回的节点顺序是
  任意的，可能与关系真实方向相反，渲染出来就成了
  `Fault -[has_fault]-> Product` 这种语义颠倒的关系链。这里分别从
  起点沿出边展开、沿入边反向展开，两路结果的每条边都保持真实方向；
  代价是「原因 ← 故障 → 方案」这种混合方向路径不会被合成一条，
  但两条分支本身都会命中，答案解释仍然完整。
- **为什么按文档删除只删关系**：实体是跨文档共享的（同一型号出现在
  多份手册里）。删除实体可能带走其它文档仍在引用的节点，导致图谱
  出现断点。删除关系后孤立实体不会参与任何路径查询，留着无害。
"""

from __future__ import annotations

from typing import Any

from shopkeeper_brain.core.graph import Entity, Relation
from shopkeeper_brain.core.retrieval import (
    GraphEdgeEvidence,
    GraphPath,
    GraphPathPreference,
)
from shopkeeper_brain.exceptions import ConfigError, StorageError
from shopkeeper_brain.knowledge_graph.schema import RELATION_SPECS, RelationType
from shopkeeper_brain.storage.graph_base import BaseGraphStore
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 多跳上限。Cypher 的路径长度不能参数化，只能拼进语句；这里先做白名单
# 校验，避免配置写错时把用户输入拼进查询。上限 5 是经验值：超过 5 跳后
# 邻域几乎覆盖整个图，召回质量必然下降，还拖慢查询。
_MAX_HOPS = 5


def _split_entity_id(entity_id: str) -> tuple[str, str]:
    """从实体 ID 拆出类型与名称。

    关系写入时若端点实体尚未存在，需要用 ID 前缀补建占位节点。
    ID 格式由 `schema.build_entity_id` 保证为 `{类型}:{名称}`，
    名称里可能还有 `:`（型号作用域的故障码），因此只切第一个。
    """
    entity_type, _, name = entity_id.partition(":")
    return entity_type or "Entity", name or entity_id


class Neo4jGraphStore(BaseGraphStore):
    """基于 Neo4j 的图存储。"""

    def __init__(
        self,
        *,
        uri: str,
        user: str,
        password: str,
        database: str = "neo4j",
        connection_timeout_seconds: float = 3.0,
    ) -> None:
        """初始化（不建立连接）。

        Args:
            uri: Bolt 连接地址，如 `bolt://localhost:7687`。
            user: 用户名。
            password: 密码。
            database: 数据库名。Neo4j 5 社区版默认库为 `neo4j`。
            connection_timeout_seconds: 建连超时。Neo4j 不可用时要尽快失败，
                让编排层降级到双路召回，而不是让用户等默认的 30 秒。
        """
        self._uri = uri
        self._user = user
        self._password = password
        self._database = database
        self._connection_timeout_seconds = connection_timeout_seconds
        self._driver_instance: Any | None = None
        self._schema_ready = False

    @property
    def _driver(self) -> Any:
        """惰性创建驱动。

        延迟导入 `neo4j`：只用向量检索的进程（评测、纯检索调试）不应
        为图谱依赖付出导入开销。
        """
        if self._driver_instance is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as error:  # pragma: no cover - 依赖已声明
                raise StorageError("未安装 neo4j 驱动，无法使用知识图谱") from error
            try:
                self._driver_instance = GraphDatabase.driver(
                    self._uri,
                    auth=(self._user, self._password),
                    connection_timeout=self._connection_timeout_seconds,
                    # 建约束是幂等操作，重复执行会返回 INFORMATION 级通知。
                    # 默认级别会把整段 GqlStatusObject 打到 stdout，污染
                    # CLI 与索引日志；只保留 WARNING 及以上。
                    notifications_min_severity="WARNING",
                )
            except Exception as error:
                raise StorageError(f"Neo4j 驱动初始化失败：{error}") from error
        return self._driver_instance

    def _run(
        self,
        query: str,
        parameters: dict[str, Any] | None = None,
    ) -> list[Any]:
        """执行一条 Cypher 并取回全部记录。

        所有数据库异常统一转成 `StorageError`：上层只需要区分「业务错误」
        与「程序缺陷」，不应该依赖 Neo4j 的异常类型。
        """
        try:
            with self._driver.session(database=self._database) as session:
                result = session.run(query, parameters or {})
                return list(result)
        except Exception as error:
            raise StorageError(f"Neo4j 查询失败：{error}") from error

    def _ensure_schema(self) -> None:
        """建唯一约束与名称索引（幂等）。

        只在第一次写入前执行。没有唯一约束时并发 MERGE 可能产生重复
        节点，而重复节点会让多跳查询返回重复路径、评测指标虚高。
        """
        if self._schema_ready:
            return
        self._run(
            "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE"
        )
        self._run("CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)")
        self._schema_ready = True

    def upsert_entities(self, entities: list[Entity]) -> None:
        """批量写入或更新实体。"""
        if not entities:
            return
        self._ensure_schema()
        rows = [
            {
                "entity_id": entity.entity_id,
                "entity_type": entity.entity_type,
                "name": entity.name,
                "properties": dict(entity.properties),
            }
            for entity in entities
        ]
        self._run(
            "UNWIND $rows AS row "
            "MERGE (e:Entity {entity_id: row.entity_id}) "
            "SET e.entity_type = row.entity_type, "
            "    e.name = row.name, "
            "    e += row.properties",
            {"rows": rows},
        )

    def upsert_relations(self, relations: list[Relation]) -> None:
        """批量写入或更新关系。

        关系类型不能参数化，因此按类型分组后用白名单拼进语句。
        未注册的类型直接跳过并告警：这类数据可能来自旧版缓存或手工
        导入，让整批写入失败会连带丢掉同批的合法关系。
        """
        if not relations:
            return
        self._ensure_schema()

        grouped: dict[str, list[dict[str, Any]]] = {}
        for relation in relations:
            if relation.relation_type not in {item.value for item in RelationType}:
                logger.warning(
                    "跳过未注册的图谱关系类型",
                    relation_type=relation.relation_type,
                )
                continue
            source_type, source_name = _split_entity_id(relation.source_id)
            target_type, target_name = _split_entity_id(relation.target_id)
            grouped.setdefault(relation.relation_type, []).append(
                {
                    "source_id": relation.source_id,
                    "target_id": relation.target_id,
                    "source_type": source_type,
                    "source_name": source_name,
                    "target_type": target_type,
                    "target_name": target_name,
                    "confidence": relation.confidence,
                    "doc_id": relation.properties.get("doc_id", ""),
                    "chunk_id": relation.properties.get("chunk_id", ""),
                    "properties": dict(relation.properties),
                }
            )

        for relation_type, rows in grouped.items():
            self._run(
                "UNWIND $rows AS row "
                "MERGE (s:Entity {entity_id: row.source_id}) "
                "ON CREATE SET s.entity_type = row.source_type, "
                "              s.name = row.source_name "
                "MERGE (t:Entity {entity_id: row.target_id}) "
                "ON CREATE SET t.entity_type = row.target_type, "
                "              t.name = row.target_name "
                f"MERGE (s)-[r:`{relation_type}` "
                "{doc_id: row.doc_id, chunk_id: row.chunk_id}]->(t) "
                "SET r += row.properties, r.confidence = row.confidence",
                {"rows": rows},
            )

    def query_neighbors(
        self,
        entity_ids: list[str],
        hops: int = 1,
        limit: int = 50,
        *,
        preference: GraphPathPreference | None = None,
    ) -> list[GraphPath]:
        """从给定实体出发查询邻域关系链。"""
        if not entity_ids or limit <= 0:
            return []
        if not 1 <= hops <= _MAX_HOPS:
            raise ConfigError(f"GRAPH_MAX_HOPS 必须在 1~{_MAX_HOPS} 之间，当前 {hops}")
        if preference is not None:
            return self._query_evidence_paths(entity_ids, hops, limit, preference)

        relation_types = [relation.value for relation in RELATION_SPECS]
        query = (
            "CALL () { "
            f"  MATCH p = (start:Entity)-[*1..{hops}]->(other:Entity) "
            "  WHERE start.entity_id IN $entity_ids "
            "    AND all(rel IN relationships(p) "
            "            WHERE type(rel) IN $relation_types) "
            "  WITH p, relationships(p) AS rels "
            "  WITH p, rels, reduce(c = 1.0, r IN rels | "
            "    CASE WHEN r.confidence < c THEN r.confidence ELSE c END) "
            "    AS confidence "
            "  RETURN [n IN nodes(p) | n.entity_id] AS nodes, "
            "         [r IN rels | type(r)] AS relation_types, "
            "         confidence "
            "  UNION "
            f"  MATCH p = (other:Entity)-[*1..{hops}]->(start:Entity) "
            "  WHERE start.entity_id IN $entity_ids "
            "    AND all(rel IN relationships(p) "
            "            WHERE type(rel) IN $relation_types) "
            "  WITH p, relationships(p) AS rels "
            "  WITH p, rels, reduce(c = 1.0, r IN rels | "
            "    CASE WHEN r.confidence < c THEN r.confidence ELSE c END) "
            "    AS confidence "
            "  RETURN [n IN nodes(p) | n.entity_id] AS nodes, "
            "         [r IN rels | type(r)] AS relation_types, "
            "         confidence "
            "} "
            "RETURN nodes, relation_types, confidence "
            "ORDER BY confidence DESC "
            "LIMIT $limit"
        )
        records = self._run(
            query,
            {
                "entity_ids": list(entity_ids),
                "relation_types": relation_types,
                "limit": limit,
            },
        )

        paths: list[GraphPath] = []
        seen: set[tuple[str, ...]] = set()
        for record in records:
            nodes = tuple(record["nodes"])
            if not nodes or nodes in seen:
                continue
            seen.add(nodes)
            paths.append(
                GraphPath(
                    nodes=nodes,
                    relations=tuple(record["relation_types"]),
                    confidence=float(record["confidence"]),
                )
            )
        return paths

    def _query_evidence_paths(
        self,
        entity_ids: list[str],
        hops: int,
        limit: int,
        preference: GraphPathPreference,
    ) -> list[GraphPath]:
        """先看题意再截断路径，同时返回旧边所保存的原文。"""
        records = self._run(
            f"""
            CALL () {{
              MATCH p = (start:Entity)-[*1..{hops}]->(:Entity)
              WHERE start.entity_id IN $entity_ids RETURN p
              UNION
              MATCH p = (:Entity)-[*1..{hops}]->(start:Entity)
              WHERE start.entity_id IN $entity_ids RETURN p
            }}
            WITH nodes(p) AS entities, relationships(p) AS rels
            WHERE all(rel IN rels WHERE type(rel) IN $relation_types)
              AND all(n IN entities WHERE single(m IN entities WHERE m = n))
              AND none(n IN entities[1..-1] WHERE n.entity_type = 'Product')
              AND (size($products) = 0 OR none(n IN entities WHERE
                   n.entity_type = 'Product' AND NOT n.entity_id IN $products))
              AND (size($doc_ids) = 0 OR head(rels).doc_id IN $doc_ids)
              AND all(rel IN rels WHERE coalesce(rel.doc_id, '') = coalesce(head(rels).doc_id, ''))
            WITH [n IN entities | n.entity_id] AS ids, [rel IN rels | type(rel)] AS relations,
                 reduce(conf = 1.0, rel IN rels | CASE WHEN rel.confidence < conf
                        THEN rel.confidence ELSE conf END) AS confidence,
                 size([n IN entities WHERE n.entity_type <> 'Product' AND any(term IN $terms
                       WHERE toLower(replace(n.name, ' ', '')) CONTAINS term)]) AS focus,
                 any(rel IN rels WHERE type(rel) IN $preferred) AS preferred,
                 [rel IN rels | {{doc_id: coalesce(rel.doc_id, ''), quote: coalesce(rel.evidence, ''),
                   chunk_ids: [id IN [rel[$chunk_key], rel[$context_key]] WHERE id IS NOT NULL AND id <> '']}}] AS evidence
            RETURN ids, relations, confidence, evidence, focus, preferred
            ORDER BY focus DESC, preferred DESC, confidence DESC, size(ids), ids, relations
            LIMIT $limit
            """,
            {
                "entity_ids": entity_ids,
                "relation_types": [relation.value for relation in RELATION_SPECS],
                "products": list(preference.product_ids),
                "doc_ids": list(preference.doc_ids),
                "terms": list(preference.focus_terms),
                "preferred": list(preference.relation_types),
                "chunk_key": "chunk_id",
                "context_key": "context_chunk_id",
                "limit": limit,
            },
        )
        return [
            GraphPath(
                tuple(record["ids"]),
                tuple(record["relations"]),
                float(record["confidence"]),
                tuple(
                    GraphEdgeEvidence(
                        item["doc_id"], item["quote"], tuple(item["chunk_ids"])
                    )
                    for item in record["evidence"]
                ),
            )
            for record in records
        ]

    def list_entity_names(self, limit: int = 5000) -> list[tuple[str, str]]:
        """列出实体 ID 与显示名，供查询期实体链接使用。"""
        if limit <= 0:
            return []
        records = self._run(
            "MATCH (e:Entity) "
            "RETURN e.entity_id AS entity_id, e.name AS name "
            "LIMIT $limit",
            {"limit": limit},
        )
        return [
            (str(record["entity_id"]), str(record["name"]))
            for record in records
            if record["entity_id"]
        ]

    def delete_by_document(self, doc_id: str) -> None:
        """删除某文档引入的全部关系。

        只删关系，不删实体，理由见模块 docstring。
        """
        if not doc_id:
            return
        self._run(
            "MATCH ()-[r]->() WHERE r.doc_id = $doc_id DELETE r",
            {"doc_id": doc_id},
        )

    def health_check(self) -> bool:
        """执行一次连通性检查。"""
        try:
            self._driver.verify_connectivity()
        except Exception as error:
            logger.warning("Neo4j 连通性检查失败", error=str(error))
            return False
        return True

    def close(self) -> None:
        """关闭驱动与连接池。"""
        if self._driver_instance is not None:
            self._driver_instance.close()
            self._driver_instance = None
            self._schema_ready = False
