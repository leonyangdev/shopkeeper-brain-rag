"""图数据库存储抽象接口。

职责：定义知识图谱存储的契约，使业务代码只依赖接口、不依赖 Neo4j。

在分层中的位置：能力层 storage 的抽象部分。

设计要点：
- **为什么阶段 1 就定义这个接口**：阶段 5 才接入 Neo4j，但到那时再改结构，
  就要动 pipeline、api、core 里所有涉及召回结果的地方。提前定义接口 +
  空实现，阶段 5 只需新增一个实现类并在工厂注册，业务代码零修改。
- **为什么接口里没有事务/批量提交的概念**：本项目的图谱写入是全量重建语义
  （同一实体重复抽取只是覆盖属性），不需要事务。过早引入事务抽象会让
  空对象实现无意义，也让真实实现被迫承担不必要的复杂度。
"""

from abc import ABC, abstractmethod

from shopkeeper_brain.core.graph import Entity, Relation
from shopkeeper_brain.core.retrieval import GraphPath, GraphPathPreference


class BaseGraphStore(ABC):
    """知识图谱存储契约。

    实现类必须保证：所有方法在空输入时安全返回，不抛异常。
    这样调用方不需要在写图谱前判断「有没有抽到东西」。
    """

    @abstractmethod
    def upsert_entities(self, entities: list[Entity]) -> None:
        """写入或更新实体。

        用 upsert 而非 insert，因为 `entity_id` 是语义稳定的（如 `Fault:E4`），
        同一实体在不同文档中被多次抽取时应当合并属性而不是新增重复节点。

        Args:
            entities: 待写入实体。允许空列表。
        """

    @abstractmethod
    def upsert_relations(self, relations: list[Relation]) -> None:
        """写入或更新关系。

        实现时需保证两端实体已存在，或自动补建占位节点 ——
        否则会出现悬空边，多跳查询时直接断裂。

        Args:
            relations: 待写入关系。允许空列表。
        """

    @abstractmethod
    def query_neighbors(
        self,
        entity_ids: list[str],
        hops: int = 1,
        limit: int = 50,
        *,
        preference: GraphPathPreference | None = None,
    ) -> list[GraphPath]:
        """从给定实体出发查询邻域关系链。

        Args:
            entity_ids: 起点实体 ID 列表。允许空列表。
            hops: 最大跳数。跳数越多召回越广，但也越容易引入无关实体，
                因此需要与 `graph_max_hops` 配置配合调优。
            limit: 返回路径数量上限。
            preference: 在路径截断前按问题筛选关系。为空时保留置信度基线。

        Returns:
            关系链列表。空输入或无命中时返回空列表。
        """

    @abstractmethod
    def list_entity_names(self, limit: int = 5000) -> list[tuple[str, str]]:
        """列出图谱中的实体 ID 与显示名。

        查询期实体链接需要知道「图谱里有哪些实体」，才能把问题里的中文
        术语（如「内存条」）映射到实体 ID。模型与故障码可以用正则识别，
        但自然语言描述的部件、原因、方案只能靠名称匹配。

        Args:
            limit: 返回数量上限。当前语料实体量很小，全量拉取即可；
                规模增长后应改为按关键词查询而不是全量扫描。

        Returns:
            `(entity_id, name)` 列表。无数据时返回空列表。
        """

    @abstractmethod
    def delete_by_document(self, doc_id: str) -> None:
        """删除某文档贡献的图谱数据。

        只删该文档引入的关系，不影响其它文档共同引用的实体 ——
        实体是共享的，关系才带来源归属。软删除文档时也走这里，
        避免已撤回文档的实体继续影响检索。

        Args:
            doc_id: 文档 ID。
        """

    @abstractmethod
    def health_check(self) -> bool:
        """连通性检查。

        Returns:
            可用返回 True。
        """

    @abstractmethod
    def close(self) -> None:
        """释放连接资源。

        空对象没有连接需要关闭，但也必须显式实现：把 close 放进契约，
        调用方就能在应用关闭时统一释放，不必判断具体实现类型。
        """
