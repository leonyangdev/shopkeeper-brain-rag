"""图片描述抽象契约。

职责：定义图片标题与描述的返回结构，以及描述器接口。

在分层中的位置：能力层 image_processing 的抽象部分，被编排层引用。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ImageDescription:
    """一张图片的标题与描述。

    Args:
        title: 简短标题，用于 Markdown 图片的 alt 文本与前端卡片标题。
        description: 2~4 句中文说明，写进正文切片，是图片内容可被文字检索的
            唯一来源。
    """

    title: str
    description: str


class BaseImageDescriber(ABC):
    """图片描述器契约。"""

    @abstractmethod
    def describe(self, image_path: Path) -> ImageDescription:
        """为一图片生成标题与描述。

        Args:
            image_path: 本地图片路径。

        Returns:
            标题与描述。

        Raises:
            ShopkeeperBrainError: 模型加载或推理失败。
        """
