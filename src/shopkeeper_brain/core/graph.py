"""知识图谱的领域模型。

职责：定义实体、关系与抽取结果的数据形状，供知识图谱能力层与存储层共享。

在分层中的位置：领域层 core/。阶段 1~4 不会被真正产生（因为抽取器是空实现），
但类型必须提前定义好 —— 阶段 5 接入 Neo4j 时，抽取器、存储、检索三者的契约
都在这里，不需要再改动任何已有文件的签名。

设计要点：
- `entity_id` 用业务语义稳定的字符串（如 `Fault:E4`），而非随机 UUID。
  原因：同一实体在多个文档、多次索引中都必须指向同一个节点，否则图谱会被
  重复节点撑爆。语义 ID 天然幂等，重复抽取只会覆盖属性而不会新增节点副本。
- 关系用 `source_id` + `relation_type` + `target_id` 三元组表达，刻意不用
  「节点持有边列表」的图对象模型：三元组更贴近 Cypher 与 LLM 结构化解出的形态，
  转换成本最低。
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entity:
    """图谱实体。

    Args:
        entity_id: 语义稳定的实体标识，格式 `{类型}:{规范化名称}`，如 `Fault:E4`。
        entity_type: 实体类型，与 settings 中的 graph_entity_types 对应，
            如 Product / Component / Fault / Cause / Solution。
        name: 实体显示名，保留原始书写形式用于展示。
        properties: 附加属性，如型号、页码等。用字典而非固定字段，
            因为不同实体类型的属性差异很大，固定字段会迫使大量留空。
    """

    entity_id: str
    entity_type: str
    name: str
    properties: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Relation:
    """图谱关系（三元组）。

    Args:
        source_id: 头实体 ID。
        relation_type: 关系类型，如 `has_cause`、`belongs_to`、`solved_by`。
        target_id: 尾实体 ID。
        properties: 关系属性，如置信度、来源文档。置信度单独存放而非放进
            属性字典，是因为检索时要按它排序，取用频繁。
        confidence: 抽取置信度，用于图谱召回排序与阈值过滤。
    """

    source_id: str
    relation_type: str
    target_id: str
    confidence: float = 1.0
    properties: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ExtractionResult:
    """一份切片的实体关系抽取结果。

    Args:
        entities: 抽出的实体。
        relations: 抽出的关系。
        entity_ids: 该切片关联的实体 ID，会回写到 ChunkMetadata.entity_ids，
            使「按实体过滤检索范围」成为可能。
    """

    entities: tuple[Entity, ...] = ()
    relations: tuple[Relation, ...] = ()
    entity_ids: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        """是否没抽到任何内容。

        空实现的抽取器恒返回空结果，调用方据此跳过写图谱的步骤，
        而不是对着空列表发一次无意义的批量写入。
        """
        return not self.entities and not self.relations
