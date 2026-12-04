"""校验本地 BGE 模型可用性与输出维度。

职责：在不依赖 Milvus 的前提下，确认两个本地模型能正常加载并产出预期形状的
      向量，避免等到索引阶段才发现模型损坏或维度不符。

在分层中的位置：脚本入口。可以直接 import 能力层与基础层。

为什么需要这个脚本：
- BGE-M3 的稀疏向量维度是 250002，Milvus 建 collection 时就按此写死。
  若模型实际输出超出该范围，索引会在写入阶段批量失败，且报错信息与
  「维度不匹配」的真实原因相距很远，排查成本高。
- 本地缓存可能只下载了配置文件而没有权重。提前验证能把问题暴露在
  项目启动阶段，而不是灌数据到一半。
"""

import sys
from pathlib import Path

from shopkeeper_brain.config.constants import EMBEDDING_DIM, SPARSE_VOCAB_SIZE
from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


def _find_local_snapshot(model_id: str, hf_home: Path) -> Path | None:
    """在 HuggingFace 缓存中定位模型快照目录。

    不直接依赖 `huggingface_hub` 的 API，是因为不同版本返回的路径结构
    略有差异，而缓存目录布局本身是稳定的。

    Args:
        model_id: 形如 `BAAI/bge-m3`。
        hf_home: HuggingFace 缓存根目录。

    Returns:
        快照目录；未找到返回 None。
    """
    repo_dir = hf_home / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not repo_dir.is_dir():
        return None
    snapshots = sorted(p for p in repo_dir.iterdir() if p.is_dir())
    return snapshots[-1] if snapshots else None


def _resolve_device() -> str:
    """选择推理设备。

    优先 MPS（Apple Silicon GPU）：BGE-M3 在 CPU 上编码几百条切片需要数分钟，
    MPS 能快数倍。不可用时退回 CPU，保证在非 Mac 环境也能跑。
    """
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _build_embedder(model_path: str, device: str) -> object:
    """构造 BGE-M3 嵌入器，兼容不同版本的 FlagEmbedding 参数名。

    这里传**本地快照目录**而不是仓库 ID（如 `BAAI/bge-m3`）。
    原因：FlagEmbedding 在初始化时会调用 `snapshot_download` 解析仓库，
    即便设了 `HF_HUB_OFFLINE=1`，部分版本仍会先发一次网络请求，
    在有代理或断网的环境下直接抛错。传本地路径可完全绕过这次解析。

    FlagEmbedding 在 1.x 期间把设备参数从 `device` 改成了 `devices`，
    因此按签名自适应，比锁死版本更省事。

    Args:
        model_path: 本地模型目录。
        device: 推理设备。

    Returns:
        BGEM3FlagModel 实例。
    """
    import inspect

    from FlagEmbedding import BGEM3FlagModel

    params = inspect.signature(BGEM3FlagModel.__init__).parameters
    kwargs: dict[str, object] = {"use_fp16": False}
    if "devices" in params:
        kwargs["devices"] = device
    elif "device" in params:
        kwargs["device"] = device
    return BGEM3FlagModel(model_path, **kwargs)


def check_embedding_model() -> bool:
    """校验 BGE-M3 的稠密与稀疏输出形状。

    Returns:
        True 表示校验通过。
    """
    settings = get_settings()
    snapshot = _find_local_snapshot(settings.embedding_model, settings.hf_home)
    if snapshot is None:
        logger.error(
            "未在本地缓存中找到模型",
            model=settings.embedding_model,
            hf_home=str(settings.hf_home),
        )
        return False

    logger.info("模型快照", path=str(snapshot))
    missing = [
        name
        for name in ("config.json", "pytorch_model.bin", "sparse_linear.pt")
        if not (snapshot / name).exists()
    ]
    if missing:
        logger.error("模型文件不完整，缺少稀疏向量权重", missing=missing)
        return False
    logger.info("稀疏向量权重存在", file="sparse_linear.pt")

    device = _resolve_device()
    logger.info("加载嵌入模型", model=settings.embedding_model, device=device)
    embedder = _build_embedder(str(snapshot), device)

    probe_texts = [
        "UT196 测量直流电压时，量程应选择略高于被测电压的档位。",
        "华为擎云 G540 加装内存条前需断开电源并释放静电。",
    ]
    output = embedder.encode(
        probe_texts,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    dense = output["dense_vecs"]
    sparse_weights = output["lexical_weights"]

    dense_dim = len(dense[0])
    if dense_dim != EMBEDDING_DIM:
        logger.error(
            "稠密向量维度不符",
            expected=EMBEDDING_DIM,
            actual=dense_dim,
        )
        return False
    logger.info("稠密向量维度正确", dim=dense_dim, count=len(dense))

    # lexical_weights 的 key 是**字符串**形式的 token id（FlagEmbedding 的返回约定），
    # 而 Milvus 的稀疏向量要求 int 键，写入前必须转换。
    # 这里顺带验证转换后的最大值落在词表范围内。
    max_token_id = max(
        (int(token) for weights in sparse_weights if weights for token in weights),
        default=0,
    )
    if max_token_id >= SPARSE_VOCAB_SIZE:
        logger.error(
            "稀疏向量键值超出词表范围",
            expected_max=SPARSE_VOCAB_SIZE - 1,
            actual=max_token_id,
        )
        return False
    logger.info(
        "稀疏向量正常",
        vocab_size=SPARSE_VOCAB_SIZE,
        max_token_id=max_token_id,
        terms_in_first_text=len(sparse_weights[0]),
    )
    return True


def check_reranker_model() -> bool:
    """校验 BGE Reranker 能对（问题, 段落）对打分。

    Returns:
        True 表示校验通过。
    """
    settings = get_settings()
    snapshot = _find_local_snapshot(settings.reranker_model, settings.hf_home)
    if snapshot is None:
        logger.error(
            "未在本地缓存中找到重排序模型",
            model=settings.reranker_model,
            hf_home=str(settings.hf_home),
        )
        return False

    device = _resolve_device()
    logger.info("加载重排序模型", model=settings.reranker_model, device=device)

    import inspect

    from FlagEmbedding import FlagReranker

    params = inspect.signature(FlagReranker.__init__).parameters
    kwargs: dict[str, object] = {"use_fp16": False}
    if "devices" in params:
        kwargs["devices"] = device
    elif "device" in params:
        kwargs["device"] = device
    # 与嵌入模型同理：传本地快照目录，避免初始化时的仓库解析请求
    reranker = FlagReranker(str(snapshot), **kwargs)

    pairs = [
        ["G540 怎么加装内存条？", "松开底盖螺丝，取下底盖后插入内存条。"],
        ["G540 怎么加装内存条？", "本显示器支持 HDMI 与 VGA 输入。"],
    ]
    scores = reranker.compute_score(pairs, normalize=True)

    # 正样本分数应高于无关样本，否则说明模型加载错了或输入顺序反了。
    if not scores[0] > scores[1]:
        logger.error("重排序结果异常：相关段落分数未高于无关段落", scores=scores)
        return False

    logger.info(
        "重排序模型正常",
        relevant_score=round(float(scores[0]), 4),
        irrelevant_score=round(float(scores[1]), 4),
    )
    return True


def main() -> int:
    """入口。

    Returns:
        进程退出码，0 表示全部通过。
    """
    configure_logging(get_settings().log_level)
    # 必须在 import transformers / FlagEmbedding 之前设置离线标志，
    # 否则这些库在导入期就会尝试联网校验。
    get_settings().apply_huggingface_env()

    logger.info("开始校验本地模型", hf_hub_offline=get_settings().hf_hub_offline)

    results = {
        "BGE-M3 嵌入模型": check_embedding_model(),
        "BGE Reranker 重排序模型": check_reranker_model(),
    }

    logger.info(
        "校验结果", **{name: ("通过" if ok else "失败") for name, ok in results.items()}
    )
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
