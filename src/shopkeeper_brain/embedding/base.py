"""向量化抽象契约。

职责：定义文本 → 稠密/稀疏向量的接口。

在分层中的位置：能力层 embedding 的抽象部分。

设计要点：
- **为什么处理结果里同时预留稀疏向量**：阶段 1 只写稠密向量，但阶段 3 需要
  启用 BGE-M3 的稀疏输出（已实现）。如果接口只返回稠密向量，阶段 3 就要改
  流水线、存储与检索三处签名；提前把 `sparse_vectors` 定义成可选字段，
  阶段 3 只改一个 `with_sparse=True` 开关。
- **为什么返回元组而不是 numpy 数组**：领域层与存储层不应依赖 numpy 的
  可变数组语义。转成不可变元组也能避免「上游修改数组影响下游」的隐蔽 bug。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingBatch:
    """一批文本的向量化结果。

    Args:
        dense_vectors: 稠密向量，顺序与输入文本一一对应。
        sparse_vectors: 稀疏向量（token id → 权重）。未请求稀疏输出时为 None；
            请求了但某条文本没有有效 token 时对应位置为空字典。
    """

    dense_vectors: tuple[tuple[float, ...], ...]
    sparse_vectors: tuple[dict[int, float], ...] | None = None

    def __len__(self) -> int:
        return len(self.dense_vectors)


class BaseEmbedder(ABC):
    """向量化器契约。"""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """稠密向量维度。建 Milvus collection 时使用。"""

    @abstractmethod
    def embed_documents(
        self,
        texts: list[str],
        *,
        with_sparse: bool = False,
    ) -> EmbeddingBatch:
        """向量化一批文档切片。

        Args:
            texts: 文本列表。允许空列表，此时返回空结果。
            with_sparse: 是否同时输出稀疏向量。阶段 1/2 为 False，阶段 3 起启用。

        Returns:
            与输入等长、顺序一致的向量批次。

        Raises:
            EmbeddingError: 模型加载失败或推理异常。
        """

    @abstractmethod
    def embed_query(self, text: str, *, with_sparse: bool = False) -> EmbeddingBatch:
        """向量化查询文本。

        单独提供查询接口而不是复用 `embed_documents`，是因为检索模型常对
        查询与文档使用不同的指令前缀或池化策略。阶段 1 两者相同，但接口
        先分开，阶段 3 调整时不影响调用方。

        Args:
            text: 查询文本。
            with_sparse: 是否同时输出稀疏向量。

        Returns:
            单元素批次。

        Raises:
            EmbeddingError: 模型加载失败或推理异常。
        """
