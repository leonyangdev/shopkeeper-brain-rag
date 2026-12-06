"""Qwen2.5-VL 本地图片描述器（Apple Silicon / MLX）。

职责：加载本地 Qwen2.5-VL-7B 4bit 模型，为 MinerU 抽出的图片生成中文标题
      与描述。

在分层中的位置：能力层 image_processing 的具体实现，实现
`BaseImageDescriber` 契约。

设计要点：
- **为什么用 MLX 而不是 PyTorch**：Apple Silicon 上 MLX 直接使用统一内存，
  7B 4bit 模型（约 8GB）在 24GB 机器上可跑，且不占额外显存；项目已有
  BGE-M3 走 MPS，两者交替执行不会互相抢显存。
- **为什么锁 `mlx-vlm==0.3.5`**：0.4+ 要求 `transformers>=5`，会把项目里
  BGE-M3 依赖的 transformers 4.57 顶掉。0.3.5 已支持 Qwen2.5-VL，且与现有
  依赖共存。
- **为什么只输出 JSON**：标题要进 `alt`，描述要进正文；结构化输出比
  「模型自由发挥」更容易稳定替换，也便于解析失败时降级。
- **为什么模型懒加载**：索引脚本可能只处理文字层文档，或用户关闭了图片
  增强；在构造阶段就加载 8GB 模型会让无关命令也变慢。
"""

import json
import re
import time
from pathlib import Path
from typing import Any

from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.image_processing.base import BaseImageDescriber, ImageDescription
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 提示词刻意限制「不要编造」：手册图片里经常有型号、端口编号、扭矩数值，
# 模型一旦幻觉，描述会把错误信息写进检索语料，比没有描述更糟。
_DESCRIPTION_PROMPT = """你是一名设备说明书图片理解助手。请用中文分析这张图片，\
并只输出一个 JSON 对象，不要输出 Markdown 代码块：
{"title": "图片标题", "description": "图片说明"}

要求：
- title 不超过 20 个汉字，概括图片主题，例如「内存条安装位置」「设备背板接口」。
- description 2~4 句，说明图片展示的设备/界面/示意图、关键部件或按钮、\
可见的文字与数值，以及它能回答什么问题。
- 如果图片是图标、装饰线或与设备操作无关，title 写「装饰图标」，\
description 写「与设备操作无关的装饰性图片」。
- 不要编造图片中不存在的型号、数值或步骤；看不清的内容不要猜。
"""

# 模型偶尔会把 JSON 包在 ```json ... ``` 里，解析前先去掉围栏。
_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class QwenVlDescriber(BaseImageDescriber):
    """基于本地 Qwen2.5-VL 的图片描述器。"""

    def __init__(
        self,
        model: str = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
        *,
        max_tokens: int = 512,
    ) -> None:
        """初始化。

        Args:
            model: 本地模型目录或 HuggingFace 仓库 ID。仓库 ID 会通过
                `snapshot_download(local_files_only=True)` 解析到本地缓存，
                不会联网。
            max_tokens: 单张图片的最大生成 token 数。描述通常 100~200 token，
                512 留足余量又不会让异常样本拖慢整批。
        """
        self._model_name = model
        self._max_tokens = max_tokens
        self._model: Any = None
        self._processor: Any = None
        self._config: dict[str, Any] | None = None

    def describe(self, image_path: Path) -> ImageDescription:
        """生成图片标题与描述。"""
        self._ensure_loaded()
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        started = time.perf_counter()
        formatted_prompt = apply_chat_template(
            self._processor,
            self._config,
            _DESCRIPTION_PROMPT,
            num_images=1,
        )
        result = generate(
            self._model,
            self._processor,
            formatted_prompt,
            image=[str(image_path)],
            max_tokens=self._max_tokens,
            temperature=0.0,
            verbose=False,
        )
        text = getattr(result, "text", str(result))
        description = parse_description(text)
        logger.info(
            "图片描述完成",
            image=image_path.name,
            title=description.title,
            seconds=round(time.perf_counter() - started, 2),
        )
        return description

    def _ensure_loaded(self) -> None:
        """懒加载模型与处理器。"""
        if self._model is not None:
            return
        try:
            from mlx_vlm import load
            from mlx_vlm.utils import load_config
        except ImportError as error:
            raise ShopkeeperBrainError(
                "未安装 mlx-vlm，无法使用本地视觉模型。"
                "请执行 `uv sync`，或设置 IMAGE_VISION_ENABLED=false。"
            ) from error

        model_path = _resolve_local_model(self._model_name)
        started = time.perf_counter()
        try:
            self._model, self._processor = load(model_path)
            self._config = load_config(model_path)
        except (OSError, RuntimeError, ValueError) as error:
            raise ShopkeeperBrainError(
                f"Qwen2.5-VL 模型加载失败：{model_path}（{error}）"
            ) from error
        logger.info(
            "Qwen2.5-VL 已加载",
            model=model_path,
            seconds=round(time.perf_counter() - started, 1),
        )


def _resolve_local_model(model: str) -> str:
    """把模型名解析为本地目录，避免运行时联网。"""
    path = Path(model).expanduser()
    if path.exists():
        return str(path)
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(model, local_files_only=True)
    except (OSError, LocalEntryNotFoundError) as error:
        raise ShopkeeperBrainError(
            f"本地找不到视觉模型 {model}。请先联网下载："
            '`HF_HUB_OFFLINE=0 uv run python -c "from huggingface_hub import '
            f"snapshot_download; snapshot_download('{model}')\"`"
        ) from error


def parse_description(raw: str) -> ImageDescription:
    """解析模型输出，解析失败时降级为纯文本。

    Args:
        raw: 模型原始输出。

    Returns:
        标题与描述。永远返回可用对象，避免单张图片解析失败中断整批索引。
    """
    text = _CODE_FENCE.sub("", raw.strip()).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            payload = json.loads(text[start : end + 1])
            title = str(payload.get("title", "")).strip()
            description = str(payload.get("description", "")).strip()
            if title or description:
                return ImageDescription(
                    title=_truncate(title or "图片", 40),
                    description=_truncate(description, 800),
                )
        except (ValueError, TypeError):
            pass

    # 模型没按 JSON 输出时，把第一行当标题、其余当描述。
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ImageDescription(title="图片", description="")
    return ImageDescription(
        title=_truncate(lines[0], 40),
        description=_truncate(" ".join(lines[1:]), 800),
    )


def _truncate(text: str, limit: int) -> str:
    """按字符数截断，避免异常长输出撑大 chunk。"""
    clean = " ".join(text.split())
    return clean[:limit]
