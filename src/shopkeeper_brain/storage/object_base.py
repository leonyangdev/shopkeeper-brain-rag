"""图片对象存储抽象契约。

职责：定义图片上传与公开访问地址的接口。

在分层中的位置：能力层 storage 的抽象部分。编排层只依赖本文件，
不直接依赖 MinIO SDK，后续换 S3 / OSS 时只新增实现并改工厂。

设计要点：
- **为什么图片不进向量库**：向量库存的是文本语义，图片原文件属于对象存储。
  把二进制塞进 Milvus 会让 collection 体积失控，也无法直接给浏览器 URL。
- **为什么要求公开只读 URL**：检索结果要能直接在 Markdown/前端展示图片。
  每次展示都签发临时 URL 会把前端与后端强耦合，也容易踩过期时间的坑；
  本地开发用公开只读桶最简单，生产环境可在桶前加 CDN 或鉴权代理。
"""

from abc import ABC, abstractmethod
from pathlib import Path


class BaseObjectStore(ABC):
    """对象存储契约。"""

    @abstractmethod
    def ensure_bucket(self) -> None:
        """确保桶存在且可公开读取。

        幂等操作：重复调用不应报错，也不应清空已有对象。
        """

    @abstractmethod
    def upload_image(self, local_path: Path, object_key: str) -> str:
        """上传一张图片并返回可公开访问的 URL。

        Args:
            local_path: 本地图片路径。
            object_key: 桶内对象键，如 `{doc_id}/p003_i009.jpg`。

        Returns:
            可直接写入 Markdown 的公开 URL。

        Raises:
            ShopkeeperBrainError: 上传失败。
        """

    @abstractmethod
    def build_url(self, object_key: str) -> str:
        """把对象键拼成公开 URL，不检查对象是否存在。"""
