"""切片领域模型。

职责：定义进入向量库的最小检索单元及其元数据。

在分层中的位置：领域层 core/，被 chunking / storage / retrieval 共同引用。

设计要点：
- ChunkMetadata 的字段必须与 Milvus collection 的标量字段一一对应。
  Milvus 加字段需要重建 collection，因此这里宁可多留字段（entity_ids、
  parent_chunk_id、chunk_level），也不要等阶段 5 做知识图谱时再改 schema。
- `heading_path` 用字符串而非层级列表：它要写进 Milvus 的 VARCHAR 字段并
  参与引用展示，字符串最直接；层级结构解析交给需要的地方自己 split。
"""

from dataclasses import dataclass, field
from datetime import datetime

from shopkeeper_brain.core.enums import ChunkLevel, SectionType


@dataclass(frozen=True)
class ChunkMetadata:
    """切片元数据，与 Milvus 标量字段一一对应。

    Args:
        chunk_id: 切片主键，格式 `{doc_id}_c{index:04d}`。
            用固定宽度序号而非随机 ID，是为了让同一文档的 chunk 在按字典序
            排序时保持原始顺序，人工核对时方便。
        doc_id: 所属文档，关联 DocumentMetadata。
        chunk_index: 切片在该文档内的序号，从 0 开始。
        file_name: 切片来源文件名。从文档层冗余到切片层，是因为检索结果
            必须能直接展示引用来源，而向量库检索只返回 chunk 行；若不带这个
            字段，每次展示引用都要再查一次文档表，且当前架构并没有文档表。
            多型号合并的文档取排序后的主文件名，保证展示稳定。
        page_no: 起始物理页码，用于引用溯源。
        heading_path: 标题层级路径，如 `第3章 > 3.2 硬件安装 > 内存`。
        char_count: 字符数。
        is_active: 软删除标记。检索默认过滤掉 False 的切片，
            这样撤回一份文档时不必物理删除向量，也不会污染检索结果。
    """

    # ── 身份 ──
    chunk_id: str
    doc_id: str
    chunk_index: int

    # ── 结构 ──
    file_name: str = ""
    page_no: int = 1
    page_range: tuple[int, ...] = ()
    heading_path: str = ""
    section_type: SectionType = SectionType.BODY
    char_count: int = 0
    token_count: int = 0

    # ── 父子（预留：阶段 5 Small-to-Big） ──
    parent_chunk_id: str | None = None
    chunk_level: ChunkLevel = ChunkLevel.SMALL

    # ── 语义（预留） ──
    summary: str = ""
    keywords: tuple[str, ...] = ()
    # 预留：阶段 5 接入知识图谱后写入实体 ID，用于按实体过滤检索范围。
    # 阶段 1 恒为空元组，但字段必须建进 schema。
    entity_ids: tuple[str, ...] = ()

    # ── 权限（预留，从文档继承） ──
    tenant_id: str = "default"

    # ── 生命周期 ──
    is_active: bool = True
    created_at: datetime | None = None

    # ── 扩展 ──
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """切片实体：文本内容 + 元数据。

    文本与元数据分开建模的好处是：切分器只负责产出 text + 元数据，
    向量化器只消费 text，存储层只写两者 —— 各层不会拿到不需要的信息。
    """

    text: str
    metadata: ChunkMetadata

    @property
    def chunk_id(self) -> str:
        """便捷访问主键，避免调用方反复写 `.metadata.chunk_id`。"""
        return self.metadata.chunk_id
