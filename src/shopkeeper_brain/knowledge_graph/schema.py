"""知识图谱的实体与关系 schema。

职责：定义允许的实体类型、关系类型、端点约束、实体 ID 规则，以及
LLM 结构化输出的校验与证据闸门。

在分层中的位置：能力层 knowledge_graph 的纯逻辑模块，不依赖 LLM、
不依赖 Neo4j。抽取器只负责「拿到 JSON」，本模块负责「判断 JSON 是否
可信、能否变成图数据」。

设计要点：
- **为什么 schema 要封闭而不是让 LLM 自由发挥**：开放抽取会不断产生
  新实体类型与新关系名，图谱很快变成无法查询的「属性堆」。封闭 schema
  让 2 跳查询的路径可预测，也让评测能统计「哪类关系带来了收益」。
- **为什么关系方向必须固定**：LLM 对同一事实可能输出
  `Product -has_component-> Component`，也可能反过来输出
  `Component -part_of-> Product`。如果两个方向都允许，同一事实会出现
  两条边，多跳查询重复计数。这里为每种关系规定唯一的头尾类型，
  方向相反的语义用另一条关系表达（has_component 与 part_of 成对存在）。
- **为什么要做证据闸门**：LLM 会把「常见知识」当成文档内容写进抽取结果。
  要求每个实体给出原文 mention、每条关系给出原文 evidence，并校验它们
  确实是窗口文本的子串，可以把大部分幻觉挡在图谱之外。闸门只做字符串
  包含判断，不引入语义相似度 —— 后者本身就会放过「意思相近但原文没有」
  的伪造证据。
- **为什么 ID 用规范化小写**：`E4`、`e4`、`Ｅ４` 在语义上是同一个故障码。
  若按原始写法建 ID，同一实体会有多个节点。显示名单独保留在 Entity.name
  中，因此规范化不影响可读性。
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

from shopkeeper_brain.core.graph import Entity, ExtractionResult, Relation

# schema 版本参与抽取缓存 key。修改实体/关系定义、提示词中的类型说明
# 或 ID 规则时必须递增，否则旧缓存会被误用，表现为「改了 schema 但结果没变」。
# v2 新增 Feature / has_feature，覆盖操作手册的「设备特性」语义。
SCHEMA_VERSION = "2"

# 故障码形态：可选字母前缀 + 分隔符 + 数字 + 可选字母后缀。
# 只用于判断「是否要按型号做作用域」，因此宁可宽松 —— 误判的代价只是
# 多一个型号前缀，漏判则会让不同型号的同名故障码合并成同一节点。
_FAULT_CODE_PATTERN = re.compile(r"^[a-z]{0,4}[-_.]?\d{1,5}[a-z]?$", re.IGNORECASE)


class EntityType(StrEnum):
    """图谱实体类型。

    取值直接作为 Neo4j 节点的 `type` 属性与 ID 前缀，因此不能随意改名。
    """

    PRODUCT = "Product"
    COMPONENT = "Component"
    FEATURE = "Feature"
    FAULT = "Fault"
    CAUSE = "Cause"
    SOLUTION = "Solution"


class RelationType(StrEnum):
    """图谱关系类型。

    每种关系只允许一种方向，见 `RELATION_SPECS`。
    """

    HAS_COMPONENT = "has_component"
    PART_OF = "part_of"
    HAS_FEATURE = "has_feature"
    HAS_FAULT = "has_fault"
    CAUSED_BY = "caused_by"
    SOLVED_BY = "solved_by"
    REQUIRES = "requires"
    APPLIES_TO = "applies_to"


@dataclass(frozen=True)
class RelationSpec:
    """一种关系的端点约束。

    Args:
        sources: 允许的头实体类型。
        targets: 允许的尾实体类型。
    """

    sources: frozenset[EntityType]
    targets: frozenset[EntityType]


# 关系白名单与方向。新增关系必须同时在这里注册，否则 LLM 输出的该关系
# 会在校验阶段被丢弃 —— 这是有意为之：宁可少一条边，也不让未定义的方向
# 进入图里污染多跳查询。
RELATION_SPECS: dict[RelationType, RelationSpec] = {
    RelationType.HAS_COMPONENT: RelationSpec(
        sources=frozenset({EntityType.PRODUCT}),
        targets=frozenset({EntityType.COMPONENT}),
    ),
    # part_of 与 has_component 语义相同、方向相反。保留两条而不是查询时
    # 反转方向，是因为 Neo4j 只对入边方向做索引；反向遍历在 2 跳查询里
    # 会让 Cypher 变成 OR 条件，无法命中关系索引。
    RelationType.PART_OF: RelationSpec(
        sources=frozenset({EntityType.COMPONENT}),
        targets=frozenset({EntityType.PRODUCT}),
    ),
    # 设备特性（如「非接触交流电压测量」「自动量程」）是操作手册的主体
    # 内容。只允许 Product 作为头，避免部件级能力被误当成整设备特性。
    RelationType.HAS_FEATURE: RelationSpec(
        sources=frozenset({EntityType.PRODUCT}),
        targets=frozenset({EntityType.FEATURE}),
    ),
    RelationType.HAS_FAULT: RelationSpec(
        sources=frozenset({EntityType.PRODUCT, EntityType.COMPONENT}),
        targets=frozenset({EntityType.FAULT}),
    ),
    RelationType.CAUSED_BY: RelationSpec(
        sources=frozenset({EntityType.FAULT}),
        targets=frozenset({EntityType.CAUSE}),
    ),
    RelationType.SOLVED_BY: RelationSpec(
        sources=frozenset({EntityType.FAULT}),
        targets=frozenset({EntityType.SOLUTION}),
    ),
    RelationType.REQUIRES: RelationSpec(
        sources=frozenset({EntityType.SOLUTION}),
        targets=frozenset({EntityType.COMPONENT}),
    ),
    RelationType.APPLIES_TO: RelationSpec(
        sources=frozenset({EntityType.SOLUTION}),
        targets=frozenset({EntityType.PRODUCT}),
    ),
}


def normalize_name(text: str) -> str:
    """把实体名规范化为 ID 片段。

    规则：NFKC 统一全角/半角 → 去首尾空白 → 连续空白压成一个空格 →
    casefold 忽略英文大小写。不做去标点：`Err-1` 与 `Err1` 在原文里是
    两个不同写法，贸然合并可能把不同故障码并成一个。

    Args:
        text: 原始实体名。

    Returns:
        规范化后的名称。空输入返回空字符串。
    """
    normalized = unicodedata.normalize("NFKC", text).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.casefold()


def is_fault_code(name: str) -> bool:
    """判断一个故障名是否像「故障码」而不是自然语言描述。

    故障码需要按型号做作用域：不同型号都可能出现 `E4`，但含义不同。
    文字型故障（如「开机无显示」）通常是通用描述，直接共享实体。
    """
    return bool(_FAULT_CODE_PATTERN.fullmatch(normalize_name(name)))


def build_entity_id(
    entity_type: EntityType,
    name: str,
    *,
    product_model: str | None = None,
) -> str:
    """构造语义稳定的实体 ID。

    格式：
    - `Product:{型号}`
    - `Component:{规范名}`
    - `Fault:{型号}:{故障码}`，文字型故障为 `Fault:{规范名}`
    - `Cause:{规范名}`
    - `Solution:{规范名}`

    Args:
        entity_type: 实体类型。
        name: 实体显示名或故障码。
        product_model: 该实体所属的产品型号。仅对故障码生效；
            文字型故障与其它实体类型会忽略它。

    Returns:
        `{类型}:{规范化名称}` 形式的 ID。

    Raises:
        ValueError: 名称为空。空 ID 会在写入时生成无法命中的节点，
            必须尽早暴露而不是静默丢弃。
    """
    normalized = normalize_name(name)
    if not normalized:
        raise ValueError(f"实体名不能为空：type={entity_type}")

    if entity_type is EntityType.FAULT and product_model and is_fault_code(name):
        normalized_model = normalize_name(product_model)
        if normalized_model:
            return f"{entity_type.value}:{normalized_model}:{normalized}"
    return f"{entity_type.value}:{normalized}"


class LLMEntity(BaseModel):
    """LLM 抽取出的一条实体。

    `mention` 必须是窗口原文中的一段文字，用于证据闸门。它不是实体名 ——
    实体名可以是规范化的短称，而 mention 用来证明「原文确实提到了它」。
    """

    type: EntityType
    name: str = Field(min_length=1)
    mention: str = Field(min_length=1)


class LLMRelation(BaseModel):
    """LLM 抽取出的一条关系。

    用 `source` / `target` 的实体名而不是 ID：LLM 不知道我们的 ID 规则，
    让模型生成 ID 只会引入格式错误。ID 在校验通过后由本模块统一构造。
    """

    source: str = Field(min_length=1)
    source_type: EntityType
    relation: RelationType
    target: str = Field(min_length=1)
    target_type: EntityType
    evidence: str = Field(min_length=1)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_endpoint_types(self) -> LLMRelation:
        """校验关系端点类型是否符合白名单。"""
        spec = RELATION_SPECS[self.relation]
        if self.source_type not in spec.sources:
            raise ValueError(
                f"关系 {self.relation} 的头实体类型不能是 {self.source_type}"
            )
        if self.target_type not in spec.targets:
            raise ValueError(
                f"关系 {self.relation} 的尾实体类型不能是 {self.target_type}"
            )
        return self


class LLMExtraction(BaseModel):
    """一次窗口抽取的完整 JSON 结构。"""

    entities: list[LLMEntity] = Field(default_factory=list)
    relations: list[LLMRelation] = Field(default_factory=list)


def _normalize_for_match(text: str) -> str:
    """把文本规范化到「只用于子串比对」的形态。

    去空白、统一全角半角、忽略大小写：LLM 复制原文时经常改动空格与
    大小写，若按原样比对会把真实证据误判为幻觉。
    """
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", "", normalized).casefold()


def _is_grounded(needle: str, haystack: str) -> bool:
    """判断 `needle` 是否是 `haystack` 的子串（忽略空白与大小写）。"""
    return is_text_mentioned(haystack, needle)


def is_text_mentioned(haystack: str, needle: str) -> bool:
    """判断一段文字是否出现在另一段文字中（忽略空白、全半角与大小写）。

    公开这个函数而不是让抽取器自己实现比对：证据闸门与「切片是否真的
    提到该实体」必须使用同一套归一化规则。两套规则不一致时，会出现
    「实体通过了闸门，却被判定不属于任何切片」的静默漏召回。

    Args:
        haystack: 被检索的文本。
        needle: 待查找的片段。空串恒返回 False —— 空片段是任何字符串的
            子串，若不拦截会让空 mention 绕过证据闸门。

    Returns:
        是否命中。
    """
    return bool(_normalize_for_match(needle)) and (
        _normalize_for_match(needle) in _normalize_for_match(haystack)
    )


def _merge_entity(target: dict[str, Entity], entity: Entity) -> None:
    """按 ID 合并实体，保留首次出现的显示名并补齐属性。

    同一窗口里 LLM 可能用不同写法多次提到同一实体（`内存` / `内存条`）。
    归一化后 ID 相同就视为同一节点；显示名保留第一次出现的写法，
    避免后出现的缩写覆盖完整名称。
    """
    existing = target.get(entity.entity_id)
    if existing is None:
        target[entity.entity_id] = entity
        return
    merged_properties = {**entity.properties, **existing.properties}
    target[entity.entity_id] = Entity(
        entity_id=existing.entity_id,
        entity_type=existing.entity_type,
        name=existing.name,
        properties=merged_properties,
    )


def build_extraction_result(
    raw: LLMExtraction,
    *,
    window_text: str,
    product_model: str | None = None,
    anchor_entities: Iterable[Entity] = (),
) -> ExtractionResult:
    """把 LLM 原始输出转成可信的图数据。

    流程：证据闸门 → ID 构造 → 实体去重 → 关系端点复核 → 关系去重。
    任何一步不通过都只丢弃对应项，不抛异常 —— 单个幻觉不应让整批
    抽取失败。

    Args:
        raw: 已通过 Pydantic 结构校验的 LLM 输出。
        window_text: 送给 LLM 的窗口原文，用于证据子串比对。
        product_model: 当前窗口所属型号，用于给故障码做作用域。
        anchor_entities: 确定性锚点实体（元数据型号、正则命中的故障码）。
            锚点不参与证据闸门：它们来自元数据或正则，不是模型生成，
            可能确实不出现在窗口正文里。

    Returns:
        可直接交给图存储或回写 `entity_ids` 的抽取结果。
    """
    entity_by_id: dict[str, Entity] = {}
    # 先把锚点放进去：同一实体在 LLM 输出里再次出现时，锚点的属性优先，
    # 因为元数据里的型号/文档归属比模型猜的更可靠。
    for anchor in anchor_entities:
        _merge_entity(entity_by_id, anchor)

    # 记录「名字 → ID」，供关系解析使用。同一名字可能对应不同型号的故障码，
    # 因此 key 用 (类型, 规范化名称) 而不是纯名称。
    id_by_name: dict[tuple[EntityType, str], str] = {}
    for entity in entity_by_id.values():
        id_by_name[(EntityType(entity.entity_type), normalize_name(entity.name))] = (
            entity.entity_id
        )

    for item in raw.entities:
        if not _is_grounded(item.mention, window_text):
            continue
        try:
            entity_id = build_entity_id(
                item.type,
                item.name,
                product_model=product_model,
            )
        except ValueError:
            continue
        entity = Entity(
            entity_id=entity_id,
            entity_type=item.type.value,
            name=item.name.strip(),
            properties={"mention": item.mention.strip()},
        )
        _merge_entity(entity_by_id, entity)
        id_by_name[(item.type, normalize_name(item.name))] = entity_id

    relation_by_key: dict[tuple[str, str, str], Relation] = {}
    for item in raw.relations:
        if not _is_grounded(item.evidence, window_text):
            continue
        source_id = id_by_name.get((item.source_type, normalize_name(item.source)))
        target_id = id_by_name.get((item.target_type, normalize_name(item.target)))
        # 端点实体没通过闸门时，关系一并丢弃：悬空边会在多跳查询里
        # 指向不存在的节点，属于最难排查的图谱错误。
        if source_id is None or target_id is None:
            continue
        key = (source_id, item.relation.value, target_id)
        existing = relation_by_key.get(key)
        if existing is not None and existing.confidence >= item.confidence:
            continue
        relation_by_key[key] = Relation(
            source_id=source_id,
            relation_type=item.relation.value,
            target_id=target_id,
            confidence=item.confidence,
            properties={"evidence": item.evidence.strip()},
        )

    entities = tuple(entity_by_id.values())
    relations = tuple(relation_by_key.values())
    return ExtractionResult(
        entities=entities,
        relations=relations,
        entity_ids=tuple(entity.entity_id for entity in entities),
    )


def schema_description() -> str:
    """生成给 LLM 的 schema 说明。

    从 `RELATION_SPECS` 生成而不是在提示词里手写一份：手写版本会与代码
    定义逐渐漂移，表现为「模型输出了合法关系却被校验丢弃」，很难发现。

    Returns:
        中文说明文本，可直接嵌入系统提示词。
    """
    lines = [
        "实体类型：",
        "- Product：产品型号，如 G540、UT196",
        "- Component：可更换或可检查的部件，如 内存条、排水泵",
        "- Feature：设备功能/能力/规格特性，如 非接触交流电压测量、自动量程、最大显示 1999",
        "- Fault：故障现象或故障码，如 E4、开机无显示",
        "- Cause：故障原因，如 排水泵堵塞、内存条松动",
        "- Solution：维修或排查方案，如 更换内存条、清理排水泵",
        "",
        "关系类型（方向固定，必须严格遵守）：",
    ]
    for relation, spec in RELATION_SPECS.items():
        sources = "/".join(sorted(item.value for item in spec.sources))
        targets = "/".join(sorted(item.value for item in spec.targets))
        lines.append(f"- {relation.value}: {sources} -> {targets}")
    return "\n".join(lines)
