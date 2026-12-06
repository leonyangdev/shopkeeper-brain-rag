"""MinIO 图片对象存储实现。

职责：复用 Milvus 编排里的 MinIO 实例，管理图片桶、上传图片并返回公开 URL。

在分层中的位置：能力层 storage 的具体实现，实现 `BaseObjectStore` 契约。

设计要点：
- **复用 Milvus 的 MinIO 而不是新建实例**：Milvus 已经自带一个 MinIO，
  本地开发再起一个只会多占端口与内存。图片放独立桶 `shopkeeper-images`，
  与 Milvus 内部的 `milvus-bucket` 完全隔离，互不影响。
- **桶策略设为公开只读**：检索结果里的 Markdown 直接写图片 URL，浏览器
  无需携带签名即可加载。生产环境应改为 CDN + 鉴权，而不是把桶永久公开。
- **对象键用 `{doc_id}/{image_id}.jpg`**：doc_id 已由内容哈希决定，
  同一文档重复索引会覆盖同一对象，不会产生孤儿图片；image_id 含页码与
  版面块序号，人工排查时能直接定位。
"""

from pathlib import Path
from urllib.parse import quote

from minio import Minio
from minio.error import S3Error

from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.storage.object_base import BaseObjectStore
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class MinioObjectStore(BaseObjectStore):
    """基于 MinIO 的图片对象存储。"""

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        *,
        secure: bool = False,
        public_base_url: str = "http://localhost:9000",
    ) -> None:
        """初始化。

        Args:
            endpoint: MinIO API 地址，如 `localhost:9000`。
            access_key: 访问密钥。
            secret_key: 私钥。
            bucket: 图片桶名。
            secure: 是否使用 HTTPS。
            public_base_url: 浏览器访问图片的基础地址。本地开发是
                `http://localhost:9000`；部署到局域网时改成对外地址，
                否则前端拿到 localhost 会指向用户自己的机器。
        """
        self._bucket = bucket
        self._public_base_url = public_base_url.rstrip("/")
        self._client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
        )

    def ensure_bucket(self) -> None:
        """确保桶存在并设置公开只读策略。"""
        try:
            if not self._client.bucket_exists(self._bucket):
                self._client.make_bucket(self._bucket)
                logger.info("MinIO 图片桶已创建", bucket=self._bucket)
            # 只允许匿名 GetObject，不允许列举或写入；这样前端可直接显示，
            # 又不会把整个桶的目录结构暴露给匿名用户。
            policy = (
                '{"Version":"2012-10-17","Statement":[{"Effect":"Allow",'
                '"Principal":{"AWS":["*"]},"Action":["s3:GetObject"],'
                f'"Resource":["arn:aws:s3:::{self._bucket}/*"]}}]}}'
            )
            self._client.set_bucket_policy(self._bucket, policy)
        except S3Error as error:
            raise ShopkeeperBrainError(
                f"MinIO 桶初始化失败：{self._bucket}（{error}）"
            ) from error

    def upload_image(self, local_path: Path, object_key: str) -> str:
        """上传图片并返回公开 URL。"""
        content_type = (
            "image/png" if local_path.suffix.lower() == ".png" else "image/jpeg"
        )
        try:
            self._client.fput_object(
                self._bucket,
                object_key,
                str(local_path),
                content_type=content_type,
            )
        except (S3Error, OSError) as error:
            raise ShopkeeperBrainError(
                f"图片上传失败：{local_path} → {object_key}（{error}）"
            ) from error
        return self.build_url(object_key)

    def build_url(self, object_key: str) -> str:
        """拼出公开 URL。

        对象键里的中文与空格必须转义，否则 Markdown 链接在浏览器里会被
        截断；当前键只含 ASCII，但转义是低成本保险。
        """
        return f"{self._public_base_url}/{self._bucket}/{quote(object_key.lstrip('/'))}"
