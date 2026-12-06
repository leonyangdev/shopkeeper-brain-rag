"""BGE cross-encoder 精排。

职责：本地加载 BAAI/bge-reranker-v2-m3，对「问题 + 候选切片」逐对打分并重排。

在分层中的位置：能力层 rerank 的具体实现，实现 `BaseReranker` 契约。

设计要点：
- **为什么用 cross-encoder 而不是继续用双塔向量**：双塔把问题与文档分别
  编码，交互只发生在最后一步余弦计算，无法捕捉「问题里的型号与文档里的
  型号是否指向同一台设备」这类细粒度匹配。cross-encoder 把两者拼成一个
  输入做完整注意力，排序更准，代价是每个候选都要一次前向，所以只适合
  处理融合后的前几十条，不适合扫全库。
- **为什么用本地快照路径**：与 BGE-M3 相同，避免 transformers 联网校验；
  `HF_HUB_OFFLINE=1` 下联网会直接失败。
- **为什么 sigmoid 归一化**：原始 logits 没有固定范围，报告里不同查询的
  分数不可比。归一化到 0~1 后，日志与前端更容易理解「这条有多相关」，
  但排序结果与不归一化时完全一致（sigmoid 单调）。
- **为什么延迟加载**：模型约 2GB，纯召回评测、单元测试不应付出这份成本。
"""

import threading
from dataclasses import replace
from pathlib import Path

from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.exceptions import RerankError
from shopkeeper_brain.rerank.base import BaseReranker
from shopkeeper_brain.utils.logging import get_logger
from shopkeeper_brain.utils.model_cache import find_local_snapshot

logger = get_logger(__name__)


class BgeReranker(BaseReranker):
    """基于 BAAI/bge-reranker-v2-m3 的本地精排器。"""

    def __init__(
        self,
        model_id: str,
        hf_home: Path,
        device: str = "auto",
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        """初始化（不加载模型）。

        Args:
            model_id: HuggingFace 模型 ID。
            hf_home: HuggingFace 缓存根目录。
            device: 设备配置，`auto` 优先 MPS/CUDA。
            batch_size: 推理批大小。精排是逐对打分，批越大显存占用越高。
            max_length: 单对文本的最大 token 数。300 字切片用 512 足够。
        """
        self._model_id = model_id
        self._hf_home = hf_home
        self._device = _resolve_device(device)
        self._batch_size = batch_size
        self._max_length = max_length
        self._model: object | None = None
        # 与嵌入器相同：MPS 推理不是线程安全的。当前精排在单线程执行，
        # 但阶段 4 的 API 可能并发处理请求，提前加锁避免偶发崩溃。
        self._inference_lock = threading.Lock()

    def _ensure_model(self) -> object:
        """加载模型（只加载一次）。"""
        if self._model is not None:
            return self._model

        snapshot = find_local_snapshot(self._model_id, self._hf_home)
        if snapshot is None:
            raise RerankError(
                f"未在 HuggingFace 缓存中找到精排模型 {self._model_id}，"
                f"缓存根目录：{self._hf_home}。请先下载模型。"
            )

        try:
            from FlagEmbedding import FlagReranker

            logger.info(
                "加载 BGE 精排模型",
                model=self._model_id,
                device=self._device,
                snapshot=str(snapshot),
            )
            self._model = FlagReranker(
                str(snapshot),
                use_fp16=self._device != "cpu",
                devices=self._device,
                batch_size=self._batch_size,
                max_length=self._max_length,
                normalize=True,
            )
        except Exception as error:
            raise RerankError(f"加载精排模型失败：{error}") from error
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """用 cross-encoder 重新排序候选切片。

        Args:
            query: 查询文本。空白查询无法打分，直接返回前 `top_k` 条。
            chunks: 候选切片。空列表直接返回空。
            top_k: 返回数量上限。

        Returns:
            按精排分数降序的候选列表。

        Raises:
            RerankError: 模型加载失败或推理异常。
        """
        if top_k <= 0 or not chunks:
            return []
        if not query.strip():
            return chunks[:top_k]

        pairs = [[query, chunk.text] for chunk in chunks]
        try:
            with self._inference_lock:
                model = self._ensure_model()
                raw_scores = model.compute_score(pairs, normalize=True)
        except RerankError:
            raise
        except Exception as error:
            raise RerankError(f"精排推理失败：{error}") from error

        # compute_score 在单条输入时返回 float，多条时返回 list/ndarray。
        # 统一成 list，避免因为候选数量为 1 而走进不同分支。
        if isinstance(raw_scores, (int, float)):
            scores = [float(raw_scores)]
        else:
            scores = [float(score) for score in raw_scores]
        if len(scores) != len(chunks):
            raise RerankError(
                f"精排分数数量与候选数量不一致：{len(scores)} != {len(chunks)}"
            )

        ranked = sorted(
            zip(chunks, scores, strict=True),
            key=lambda item: (-item[1], item[0].chunk_id),
        )[:top_k]
        return [
            replace(chunk, score=score, rank=rank)
            for rank, (chunk, score) in enumerate(ranked, start=1)
        ]


def _resolve_device(configured: str) -> str:
    """把配置里的设备名解析为实际可用设备。"""
    if configured != "auto":
        return configured
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
