"""检索结果领域模型。

职责：定义召回阶段产出的数据结构，包括多路召回的来源标记与图谱关系链。

在分层中的位置：领域层 core/，被 retrieval / rerank / generation 共同引用。

设计要点：
- `graph_paths` 从阶段 1 就存在，默认 None。阶段 5 接入知识图谱后填充，
  此时上游代码（精排、生成、前端）无需任何修改即可展示关系链。
  这就是「预留」的实际形态：不是留注释，而是留字段与消费它的通路。
- `score` 语义随来源变化：稠密召回是余弦相似度，稀疏召回是 lexical weight，
  图谱召回是路径置信度。三者量纲不同，因此融合必须用只看排名的 RRF，
  而不是直接加权求和 —— 详见 ReciprocalRankFusion 的设计说明。
"""

from dataclasses import dataclass

from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource


@dataclass(frozen=True)
class GraphEdgeEvidence:
    """边的原文定位。旧图有文档和原文，新索引也可提供直接切片 ID。"""

    doc_id: str = ""
    quote: str = ""
    chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphPathPreference:
    """用于路径截断前的产品范围、问题关键词和优先关系。"""

    product_ids: tuple[str, ...] = ()
    focus_terms: tuple[str, ...] = ()
    relation_types: tuple[str, ...] = ()
    doc_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphPath:
    """图谱召回附带的关系链。

    保留节点序列与关系序列，是为了让答案能解释「为什么这样推断」。
    例如「E4 → 由 排水泵 引起 → 排水泵 属于 排水系统」，用户能顺着链条核对。

    Args:
        nodes: 实体 ID 序列，长度比 relations 多 1。
        relations: 关系类型序列，如 `has_cause`、`belongs_to`。
        confidence: 路径置信度，用于与向量分数一起参与排序。
        evidence: 沿路径的边出处，缺少原文的旧路径允许为空。
    """

    nodes: tuple[str, ...]
    relations: tuple[str, ...]
    confidence: float = 1.0
    evidence: tuple[GraphEdgeEvidence, ...] = ()

    def as_readable(self) -> str:
        """渲染成人类可读的关系链，用于日志与前端调试展示。"""
        if not self.relations:
            return " → ".join(self.nodes)
        parts = [self.nodes[0]]
        for relation, node in zip(self.relations, self.nodes[1:], strict=False):
            parts.append(f"-[{relation}]->")
            parts.append(node)
        return " ".join(parts)


@dataclass(frozen=True)
class RetrievedChunk:
    """一条召回结果。

    Args:
        chunk_id: 切片主键。
        text: 切片文本。冗余存放而非只存 ID，是因为检索后立刻要送进精排与
            Prompt，再回查一次存储会多一次网络往返。
        score: 该路召回给出的分数。注意量纲随 source 不同，不可跨路直接比较。
        source: 来源标记，用于融合去重与评测拆解。
        metadata: 切片元数据，引用展示与过滤依赖它。
        rank: 在来源路内的排名，从 1 开始。RRF 只用 rank，不用 score。
        graph_paths: 图谱关系链。阶段 1~4 恒为 None。
        graph_support: 有原文出处的路径质量信号。0 表示尚未验证边出处。
        evidence_group: 需共同阅读的切片 ID，例如拆开的表头与数据行。
    """

    chunk_id: str
    text: str
    score: float
    source: RecallSource
    metadata: ChunkMetadata
    rank: int = 0
    graph_paths: tuple[GraphPath, ...] | None = None
    graph_support: float = 0.0
    evidence_group: tuple[str, ...] = ()

    @property
    def grounded_entity_ids(self) -> tuple[str, ...]:
        """取当前段落可用于排序的图实体，按路径顺序去重。

        Returns:
            同时属于已核实路径和本切片的非产品节点。仅连接到产品时为空。
            一条路径可能跨段落，只根据路径取词会把另一段的结论带进当前段。

        Raises:
            无。旧图缺少出处时没有可用锚点。
        """
        if self.graph_support <= 0:
            return ()
        return tuple(
            dict.fromkeys(
                node
                for path in self.graph_paths or ()
                for node in path.nodes
                if not node.startswith("Product:") and node in self.metadata.entity_ids
            )
        )

    @property
    def has_graph_context(self) -> bool:
        """是否携带图谱上下文。

        生成阶段据此决定是否在 Prompt 中附加关系链说明，
        避免为普通向量召回结果拼装空的关系描述。
        """
        return bool(self.graph_paths)
