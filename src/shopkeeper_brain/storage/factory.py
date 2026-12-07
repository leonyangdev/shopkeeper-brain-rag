"""存储层工厂。

职责：按配置产出存储实现实例，是「配置 → 实现」的唯一决策点。

在分层中的位置：能力层 storage 的装配点。编排层通过工厂拿到实现，
不直接 import 具体类。

设计要点：
- 工厂是唯一知道「配置项对应哪个实现」的地方。业务代码只拿到接口，
  因此新增实现在这里加一个分支即可，不会波及调用方。
- 返回值用 `lru_cache` 缓存：图数据库连接应复用而不是每次查询重建。
  缓存的 key 是配置值而非无参，这样测试里改配置后能拿到不同实例。
- 阶段 5 接入 Neo4j 时，本文件的 `_build_graph_store` 增加一个分支即可，
  其余代码零修改。
"""

from functools import lru_cache

from shopkeeper_brain.config.constants import EMBEDDING_DIM
from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.exceptions import ConfigError
from shopkeeper_brain.storage.base import BaseVectorStore
from shopkeeper_brain.storage.graph_base import BaseGraphStore
from shopkeeper_brain.storage.milvus_store import MilvusVectorStore
from shopkeeper_brain.storage.minio_store import MinioObjectStore
from shopkeeper_brain.storage.neo4j_store import Neo4jGraphStore
from shopkeeper_brain.storage.null_graph_store import NullGraphStore
from shopkeeper_brain.storage.object_base import BaseObjectStore


@lru_cache(maxsize=4)
def _build_graph_store(
    neo4j_enabled: bool,
    neo4j_uri: str,
    neo4j_user: str,
    neo4j_password: str,
    neo4j_database: str,
    neo4j_connection_timeout_seconds: float,
) -> BaseGraphStore:
    """按配置构造图存储实例。

    参数直接取配置的原始值而不是整个 `Settings` 对象，是为了让缓存 key
    明确可控 —— 传 Settings 会因对象不可哈希而无法缓存，
    传可变对象则可能因内部字段变化导致缓存失效判断错误。

    Args:
        neo4j_enabled: 是否启用 Neo4j。
        neo4j_uri: Neo4j 连接地址。
        neo4j_user: 用户名。
        neo4j_password: 密码。
        neo4j_database: 数据库名。
        neo4j_connection_timeout_seconds: 建连超时秒数。

    Returns:
        图存储实现。

    Raises:
        ConfigError: 启用了 Neo4j 但密码为空。空密码连接必然失败，
            提前报错比让每次查询都抛 ServiceUnavailable 更容易定位。
    """
    if not neo4j_enabled:
        return NullGraphStore()

    if not neo4j_password:
        raise ConfigError(
            "NEO4J_ENABLED=true 但 NEO4J_PASSWORD 为空。"
            "请与 docker-compose.infra.yml 中 NEO4J_AUTH 的密码保持一致。"
        )
    return Neo4jGraphStore(
        uri=neo4j_uri,
        user=neo4j_user,
        password=neo4j_password,
        database=neo4j_database,
        connection_timeout_seconds=neo4j_connection_timeout_seconds,
    )


def get_graph_store(settings: Settings | None = None) -> BaseGraphStore:
    """获取图存储实例。

    Args:
        settings: 配置。省略时使用全局单例。

    Returns:
        未启用图谱时为 `NullGraphStore`，启用后为 `Neo4jGraphStore`。
    """
    resolved = settings or get_settings()
    return _build_graph_store(
        resolved.neo4j_enabled,
        resolved.neo4j_uri,
        resolved.neo4j_user,
        resolved.neo4j_password,
        resolved.neo4j_database,
        resolved.neo4j_connection_timeout_seconds,
    )


def reset_graph_store_cache() -> None:
    """清除图存储缓存。仅供测试使用。"""
    _build_graph_store.cache_clear()


@lru_cache(maxsize=2)
def _build_vector_store(
    uri: str,
    collection_name: str,
    dimension: int,
    search_ef: int,
) -> BaseVectorStore:
    """按配置构造向量存储实例。

    参数取原始配置值而非 `Settings` 对象，理由与图存储工厂相同：
    保证缓存键可哈希、语义明确。
    """
    return MilvusVectorStore(
        uri=uri,
        collection_name=collection_name,
        dimension=dimension,
        search_ef=search_ef,
    )


def get_vector_store(settings: Settings | None = None) -> BaseVectorStore:
    """获取向量存储实例。

    Args:
        settings: 配置。省略时使用全局单例。

    Returns:
        Milvus 向量存储。同一进程内复用同一连接。
    """
    resolved = settings or get_settings()
    return _build_vector_store(
        resolved.milvus_uri,
        resolved.milvus_collection,
        EMBEDDING_DIM,
        resolved.dense_search_ef,
    )


def reset_vector_store_cache() -> None:
    """清除向量存储缓存。仅供测试使用。"""
    _build_vector_store.cache_clear()


@lru_cache(maxsize=2)
def _build_object_store(
    endpoint: str,
    access_key: str,
    secret_key: str,
    bucket: str,
    secure: bool,
    public_base_url: str,
) -> BaseObjectStore:
    """按配置构造图片对象存储。

    参数取原始值而非 `Settings`，理由与向量存储工厂相同：保证缓存键
    可哈希且语义明确。
    """
    return MinioObjectStore(
        endpoint=endpoint,
        access_key=access_key,
        secret_key=secret_key,
        bucket=bucket,
        secure=secure,
        public_base_url=public_base_url,
    )


def get_object_store(settings: Settings | None = None) -> BaseObjectStore:
    """获取图片对象存储实例。

    Args:
        settings: 配置。省略时使用全局单例。

    Returns:
        MinIO 对象存储。同一进程内复用同一客户端。
    """
    resolved = settings or get_settings()
    return _build_object_store(
        resolved.minio_endpoint,
        resolved.minio_access_key,
        resolved.minio_secret_key,
        resolved.minio_bucket,
        resolved.minio_secure,
        resolved.minio_public_base_url,
    )


def reset_object_store_cache() -> None:
    """清除对象存储缓存。仅供测试使用。"""
    _build_object_store.cache_clear()
