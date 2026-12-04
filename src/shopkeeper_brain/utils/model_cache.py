"""本地模型缓存定位。

职责：在 HuggingFace 缓存目录中定位已下载的模型快照路径。

在分层中的位置：基础层 utils/。纯文件系统操作，不依赖模型库。

设计要点：
- **为什么必须传本地快照路径给 FlagEmbedding**：它的 `BGEM3FlagModel`
  在收到仓库 ID（`BAAI/bge-m3`）时会调用 `snapshot_download`，即便设置了
  `HF_HUB_OFFLINE=1`，部分版本仍会先发一次网络请求；在配置了 SOCKS 代理
  或断网的环境下直接抛错。传本地目录可以完全绕过仓库解析。
- **为什么自己遍历目录而不调用 `huggingface_hub` API**：缓存目录布局
  （`hub/models--<org>--<model>/snapshots/<hash>`）多年稳定，而 API 的
  返回结构随版本变化。用目录布局更稳，也让这段逻辑可单测。
"""

from pathlib import Path


def find_local_snapshot(model_id: str, hf_home: Path) -> Path | None:
    """在 HuggingFace 缓存中定位模型快照目录。

    Args:
        model_id: 形如 `BAAI/bge-m3` 的模型 ID。
        hf_home: HuggingFace 缓存根目录（通常是 `~/.cache/huggingface`）。

    Returns:
        最新的快照目录；未找到返回 None。
    """
    repo_dir = hf_home / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not repo_dir.is_dir():
        return None
    snapshots = sorted(path for path in repo_dir.iterdir() if path.is_dir())
    return snapshots[-1] if snapshots else None
