"""向量存储抽象契约。

职责：定义 collection 管理、写入、删除、检索的接口。

在分层中的位置：能力层 storage 的抽象部分。编排层与检索层只依赖本文件。

设计要点：
- **为什么写入单位是 `ChunkRecord` 而不是裸 dict**：向量库 schema 与领域模型
  必须保持映射关系。用 dataclass 把「切片 + 文档元数据 + 两路向量」绑在一起，
  可以在写入前做类型检查；裸 dict 一旦字段名写错，Milvus 只会静默返回空结果。
- **为什么文档级字段要冗余到切片行**：Milvus 的检索过滤只能作用于当前
  collection 的标量字段。若把品牌、型号放在独立文档表，`product_models == "G540"`
  就无法与向量检索组合。冗余存储是向量库场景的常规去规范化做法，代价是
  存储放大，换来的是过滤能力。
- **为什么检索默认过滤 `is_active` 与租户**：软删除与多租户隔离必须在存储层
  兜底。若依赖每个调用方自己拼 filter，漏一处就会召回已撤回文档或越权数据。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from shopkeeper_brain.core.chunk import Chunk
from shopkeeper_brain.core.document import DocumentMetadata
from shopkeeper_brain.core.product_scope import ProductScope
from shopkeeper_brain.core.retrieval import RetrievedChunk


@dataclass(frozen=True)
class ChunkRecord:
    """一条待写入向量库的完整记录。

    Args:
        chunk: 切片文本与元数据。
        document: 切片所属文档的元数据。其中品牌、型号、文档类型等字段会被
            冗余写进切片行，用于检索过滤。
        dense_vector: 稠密向量。
        sparse_vector: 稀疏向量（token id → 权重）。阶段 1/2 为 None，
            阶段 3 起启用。
    """

    chunk: Chunk
    document: DocumentMetadata
    dense_vector: tuple[float, ...]
    sparse_vector: dict[int, float] | None = None


@dataclass(frozen=True)
class DocumentRecord:
    """从切片行聚合出的文档摘要。

    向量库没有独立的文档表，文档级信息分散在每条切片行上。API 的文档
    列表需要「一份文档一行」，因此在存储层做聚合，而不是让上层拿到
    几千条切片再自己 group by。

    Args:
        doc_id: 文档 ID。
        file_names: 该文档合并后的全部文件名。
        product_models: 全部适用型号。
        brand: 品牌。
        product_line: 产品线。
        category: 品类。
        doc_type: 文档类型。
        chunk_count: 切片数。
        is_active: 是否至少有一条切片未软删除。
    """

    doc_id: str
    file_names: tuple[str, ...]
    product_models: tuple[str, ...]
    brand: str = ""
    product_line: str = ""
    category: str = ""
    doc_type: str = ""
    chunk_count: int = 0
    is_active: bool = True


class BaseVectorStore(ABC):
    """向量存储契约。"""

    @abstractmethod
    def ensure_collection(self, *, recreate: bool = False) -> None:
        """确保 collection 存在且 schema 正确。

        Args:
            recreate: 为 True 时先删除再重建。重建会清空全部数据，
                仅在 schema 变更或明确要求重建时使用。
        """

    @abstractmethod
    def upsert(self, records: list[ChunkRecord]) -> None:
        """写入或覆盖切片记录。

        Args:
            records: 待写入记录。允许空列表。
        """

    @abstractmethod
    def delete_by_document(self, doc_id: str) -> None:
        """物理删除某文档的全部切片。

        用于重建索引：切片参数变化后 chunk 数量会变，旧的尾部切片若不清掉
        会残留成孤儿数据。软删除请用 `set_document_active`。

        Args:
            doc_id: 文档 ID。
        """

    @abstractmethod
    def set_document_active(self, doc_id: str, *, active: bool) -> None:
        """软删除/恢复文档。

        通过批量改写 `is_active` 实现，不删除向量，保留可恢复与审计能力。

        Args:
            doc_id: 文档 ID。
            active: True 恢复，False 撤回。
        """

    @abstractmethod
    def flush(self) -> None:
        """把内存中的写入持久化，使数据对检索可见。"""

    @abstractmethod
    def count_chunks(self, expr: str | None = None) -> int:
        """统计切片数量。

        Args:
            expr: 过滤表达式。省略时统计全部切片。

        Returns:
            数量。
        """

    @abstractmethod
    def list_documents(self) -> list[DocumentRecord]:
        """聚合出全部文档摘要。

        当前实现一次性扫描全部切片行并在客户端聚合。数据量在数万条以内
        足够用；若未来语料规模增长到百万级，应改为独立的文档表或
        Milvus 的分组查询。

        Returns:
            按文件名排序的文档摘要列表。
        """

    @abstractmethod
    def resolve_product_scope(
        self, question: str, *, tenant_id: str | None = None
    ) -> ProductScope | None:
        """从可用手册中匹配型号，供三路召回共享同一文档范围。

        Args:
            question: 用户原始问题，避免将改写模型补出的型号当成用户约束。
            tenant_id: 当前租户，只允许从其可见文档推导范围。

        Returns:
            命中手册的并集。无法确定型号时返回 None，保留原始召回。

        Raises:
            StorageError: 无法读取手册目录。
        """

    @abstractmethod
    def count_document_chunks(self, doc_id: str) -> int:
        """统计某文档的切片数。

        删除文档前用它给出「删了多少条」的反馈，也用于文档详情展示。

        Args:
            doc_id: 文档 ID。

        Returns:
            切片数量。
        """

    @abstractmethod
    def search_dense(
        self,
        vector: tuple[float, ...],
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        include_inactive: bool = False,
    ) -> list[RetrievedChunk]:
        """稠密向量检索。

        Args:
            vector: 查询向量。
            top_k: 返回数量。
            tenant_id: 租户过滤。省略时不过滤租户。
            expr: 额外的标量过滤表达式，如 `product_models[0] == "G540"`。
            include_inactive: 是否包含已软删除切片。默认 False。

        Returns:
            按相似度降序的召回结果，`source` 为 DENSE。
        """

    @abstractmethod
    def search_sparse(
        self,
        vector: dict[int, float],
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        include_inactive: bool = False,
    ) -> list[RetrievedChunk]:
        """稀疏向量检索。

        稀疏向量的分值是「查询词权重 × 文档词权重」的内积，量纲与稠密
        余弦相似度完全不同，因此调用方不能把两路分数直接比较大小；
        融合必须走只看排名的 RRF，或先做归一化。

        Args:
            vector: 查询稀疏向量（token id → 权重）。空字典直接返回空列表，
                因为空稀疏向量在 Milvus 中无法形成有意义的检索条件。
            top_k: 返回数量。
            tenant_id: 租户过滤。省略时不过滤租户。
            expr: 额外的标量过滤表达式。
            include_inactive: 是否包含已软删除切片。默认 False。

        Returns:
            按内积降序的召回结果，`source` 为 SPARSE。
        """

    @abstractmethod
    def search_by_entity_ids(
        self,
        entity_ids: list[str],
        top_k: int,
        *,
        tenant_id: str | None = None,
        expr: str | None = None,
        include_inactive: bool = False,
    ) -> list[RetrievedChunk]:
        """按实体 ID 反查切片。

        图谱召回先用实体链接找到图谱节点，再通过本方法回到原文 ——
        图谱只保存实体与关系，不能直接给出可读文本。`entity_ids` 是
        索引时回写到切片的字段，正是为这一步预留的。

        Args:
            entity_ids: 目标实体 ID。空列表直接返回空结果。
            top_k: 返回数量上限。
            tenant_id: 租户过滤。
            expr: 额外标量过滤表达式。
            include_inactive: 是否包含已软删除切片。

        Returns:
            命中切片，`source` 为 `GRAPH`。分数由调用方按关系链置信度
            重新赋值，存储层不伪造分数。
        """

    @abstractmethod
    def query_rows(
        self,
        expr: str,
        output_fields: list[str],
        limit: int = 100,
    ) -> list[dict]:
        """按标量条件查询原始行，用于检查与调试。

        Args:
            expr: 过滤表达式。
            output_fields: 需要的字段。
            limit: 返回上限。

        Returns:
            原始行列表。
        """

    def find_graph_evidence(
        self,
        *,
        doc_ids: tuple[str, ...] = (),
        chunk_ids: tuple[str, ...] = (),
        neighbors: tuple[tuple[str, int], ...] = (),
        limit: int,
        tenant_id: str | None = None,
        expr: str | None = None,
    ) -> list[RetrievedChunk]:
        """按路径出处找正文。仓库可按文档、切片或相邻位置批量回查。

        所有条件都必须遵守租户、软删除和附加过滤，无法回查时返回空结果。
        """
        return []

    @abstractmethod
    def drop_collection(self) -> None:
        """删除 collection。仅用于测试与重建。"""
