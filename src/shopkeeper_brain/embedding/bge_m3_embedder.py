"""BGE-M3 向量化实现。

职责：本地加载 BAAI/bge-m3，一次前向输出稠密向量（阶段 3 起同时输出稀疏向量）。

在分层中的位置：能力层 embedding 的具体实现，实现 `BaseEmbedder` 契约。

设计要点：
- **为什么用 FlagEmbedding 而不是 sentence-transformers**：BGE-M3 的稀疏
  lexical weight 依赖模型自带的 `sparse_linear.pt`，`sentence-transformers`
  只能拿到稠密向量。换实现就意味着阶段 3 要额外引入 BM25 组件，架构多一套
  召回通路。用 FlagEmbedding 一个模型解决两路，是项目简化的关键。
- **为什么传本地快照路径**：见 `utils/model_cache.py` 的说明 —— 否则
  FlagEmbedding 会尝试联网解析仓库，在代理/离线环境下直接失败。
- **为什么 fp16 只在 GPU/MPS 上开启**：CPU 的 fp16 支持不完整，部分算子会
  回退到 fp32 甚至报错；GPU/MPS 上 fp16 能显著降低显存并提速。设备与精度
  绑定判断，避免暴露一个「配错就崩」的开关。
- **为什么延迟加载模型**：模型初始化约 2 秒并占用数百 MB 内存。单元测试
  与只跑解析的场景不应付出这个成本；首次 `embed_*` 时才加载。
"""

import inspect
import threading
from pathlib import Path

from shopkeeper_brain.config.constants import EMBEDDING_DIM
from shopkeeper_brain.embedding.base import BaseEmbedder, EmbeddingBatch
from shopkeeper_brain.exceptions import EmbeddingError
from shopkeeper_brain.utils.logging import get_logger
from shopkeeper_brain.utils.model_cache import find_local_snapshot

logger = get_logger(__name__)


def resolve_device(configured: str) -> str:
    """把配置里的设备名解析为实际可用的设备。

    Args:
        configured: `auto` / `mps` / `cuda` / `cpu`。

    Returns:
        实际设备名。`auto` 优先 MPS（Apple Silicon），其次 CUDA，最后 CPU。
    """
    if configured != "auto":
        return configured
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class BgeM3Embedder(BaseEmbedder):
    """基于 BAAI/bge-m3 的本地向量化器。"""

    def __init__(
        self,
        model_id: str,
        hf_home: Path,
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 1024,
    ) -> None:
        """初始化（不加载模型）。

        Args:
            model_id: HuggingFace 模型 ID，如 `BAAI/bge-m3`。
            hf_home: HuggingFace 缓存根目录。
            device: 设备配置，`auto` 表示自动选择。
            batch_size: 推理批大小。
            max_length: 单条文本最大 token 数。
        """
        self._model_id = model_id
        self._hf_home = hf_home
        self._device = resolve_device(device)
        self._batch_size = batch_size
        self._max_length = max_length
        self._model: object | None = None
        # 多路召回会在线程池里同时调用稠密与稀疏编码。MPS 上的 PyTorch
        # 推理不是线程安全的：并发调用会出现
        # `Destination NDArray and Accumulator NDArray cannot have different
        # datatype` 之类的断言崩溃。锁只包住模型推理，Milvus 检索仍可并行。
        self._inference_lock = threading.Lock()

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM

    def _ensure_model(self) -> object:
        """加载模型（只加载一次）。"""
        if self._model is not None:
            return self._model

        snapshot = find_local_snapshot(self._model_id, self._hf_home)
        if snapshot is None:
            raise EmbeddingError(
                f"未在 HuggingFace 缓存中找到模型 {self._model_id}，"
                f"缓存根目录：{self._hf_home}。请先下载模型。"
            )

        try:
            from FlagEmbedding import BGEM3FlagModel

            params = inspect.signature(BGEM3FlagModel.__init__).parameters
            kwargs: dict[str, object] = {
                "use_fp16": self._device != "cpu",
                "batch_size": self._batch_size,
            }
            # FlagEmbedding 1.x 把设备参数从 device 改成了 devices，
            # 按签名自适应比锁死版本更稳。
            if "devices" in params:
                kwargs["devices"] = self._device
            elif "device" in params:
                kwargs["device"] = self._device
            logger.info(
                "加载 BGE-M3",
                model=self._model_id,
                device=self._device,
                snapshot=str(snapshot),
            )
            # 传本地目录而不是仓库 ID，避免初始化时的联网解析。
            self._model = BGEM3FlagModel(str(snapshot), **kwargs)
        except Exception as error:
            raise EmbeddingError(f"加载 BGE-M3 失败：{error}") from error
        return self._model

    def embed_documents(
        self,
        texts: list[str],
        *,
        with_sparse: bool = False,
    ) -> EmbeddingBatch:
        """向量化一批文档切片。"""
        return self._encode(texts, with_sparse=with_sparse)

    def embed_query(self, text: str, *, with_sparse: bool = False) -> EmbeddingBatch:
        """向量化查询文本。"""
        return self._encode([text], with_sparse=with_sparse)

    def _encode(self, texts: list[str], *, with_sparse: bool) -> EmbeddingBatch:
        """执行推理并转换输出。

        Args:
            texts: 文本列表。
            with_sparse: 是否输出稀疏向量。

        Returns:
            向量批次。

        Raises:
            EmbeddingError: 推理异常。
        """
        if not texts:
            return EmbeddingBatch(
                dense_vectors=(),
                sparse_vectors=() if with_sparse else None,
            )

        try:
            # 锁内同时完成加载与推理：否则两个线程可能同时进入
            # `_ensure_model`，把数百 MB 的模型加载两遍。
            with self._inference_lock:
                model = self._ensure_model()
                output = model.encode(
                    texts,
                    batch_size=self._batch_size,
                    max_length=self._max_length,
                    return_dense=True,
                    return_sparse=with_sparse,
                    return_colbert_vecs=False,
                )
        except Exception as error:
            raise EmbeddingError(f"BGE-M3 推理失败：{error}") from error

        dense = tuple(
            tuple(float(value) for value in vector) for vector in output["dense_vecs"]
        )
        sparse: tuple[dict[int, float], ...] | None = None
        if with_sparse:
            # FlagEmbedding 返回的 key 是**字符串**形式的 token id，
            # 而 Milvus 的稀疏向量要求 int 键，必须在这里转换。
            # 权重为 0 的项没有检索意义，直接剔除以减小存储体积。
            sparse = tuple(
                {
                    int(token): float(weight)
                    for token, weight in weights.items()
                    if float(weight) > 0.0
                }
                for weights in output["lexical_weights"]
            )
        return EmbeddingBatch(dense_vectors=dense, sparse_vectors=sparse)
