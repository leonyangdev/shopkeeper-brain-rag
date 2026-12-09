"""健康检查路由。

职责：报告服务自身与关键依赖的可用性，不触发模型加载。

在分层中的位置：api/ 路由层。

设计要点：
- **健康检查必须轻量**：它会被监控高频调用。这里只做一次 Milvus 计数
  查询与本地缓存目录检测，不加载 BGE-M3，也不调用 LLM。
- **`degraded` 而不是直接 5xx**：Milvus 暂时不可用时，服务本身还活着，
  Swagger 与错误结构仍然可用。返回 200 + degraded 让运维能区分
  「进程挂了」与「依赖挂了」。
"""

from fastapi import APIRouter, Depends

from shopkeeper_brain.api.deps import ApiContainer, get_container
from shopkeeper_brain.api.schemas import HealthComponent, HealthData
from shopkeeper_brain.core.ablation import config_fingerprint
from shopkeeper_brain.utils.logging import get_logger, get_trace_id
from shopkeeper_brain.utils.model_cache import find_local_snapshot

logger = get_logger(__name__)

router = APIRouter(tags=["健康检查"])


@router.get(
    "/health",
    response_model=HealthData,
    summary="健康检查",
    description=(
        "返回服务与依赖组件的状态。`status=ok` 表示全部关键依赖可用；"
        "`degraded` 表示服务进程正常但至少一个依赖不可用（详情见 components）。"
        "本接口不加载本地模型，可被监控高频调用。"
    ),
)
def health(container: ApiContainer = Depends(get_container)) -> HealthData:
    """检查服务状态。"""
    settings = container.settings
    components: dict[str, HealthComponent] = {}

    try:
        chunk_count = container.vector_store.count_chunks()
        components["milvus"] = HealthComponent(
            status="ok",
            detail=f"{chunk_count} 个切片",
        )
    except Exception as error:
        components["milvus"] = HealthComponent(
            status="error",
            detail=f"连接或查询失败：{error}",
        )

    # 构造 store 本身就会连库并建表，因此连接失败可能在取属性时抛出，
    # 必须和 ping 一起兜住 —— 健康检查不能因为依赖挂了而自己 500。
    try:
        postgres_ok = container.conversation_store.ping()
        components["postgres"] = HealthComponent(
            status="ok" if postgres_ok else "error",
            detail="对话记录库连接正常" if postgres_ok else "连接失败",
        )
    except Exception as error:
        components["postgres"] = HealthComponent(
            status="error",
            detail=f"连接失败：{error}",
        )

    embedding_snapshot = find_local_snapshot(
        settings.embedding_model,
        settings.hf_home,
    )
    components["embedding_model"] = HealthComponent(
        status="ok" if embedding_snapshot else "missing",
        detail=(
            f"本地缓存可用：{settings.embedding_model}"
            if embedding_snapshot
            else f"未在 {settings.hf_home} 找到 {settings.embedding_model}"
        ),
    )

    reranker_snapshot = find_local_snapshot(
        settings.reranker_model,
        settings.hf_home,
    )
    components["reranker_model"] = HealthComponent(
        status="ok" if reranker_snapshot else "missing",
        detail=(
            f"本地缓存可用：{settings.reranker_model}"
            if reranker_snapshot
            else f"未在 {settings.hf_home} 找到 {settings.reranker_model}"
        ),
    )

    components["llm"] = HealthComponent(
        status="ok" if settings.llm_api_key else "missing",
        detail=(
            f"{settings.llm_provider}/{settings.llm_model}"
            if settings.llm_api_key
            else "未配置 LLM_API_KEY，问答将无法生成答案"
        ),
    )

    # 未启用图谱时不构造连接（工厂返回空实现，health_check 恒为 True）。
    # 启用后用真实探活，Neo4j 挂了必须能在健康检查里看见，
    # 否则图谱召回会一直「静默返回空结果」，极难排查。
    if not settings.neo4j_enabled:
        components["neo4j"] = HealthComponent(
            status="disabled",
            detail="未启用知识图谱（NEO4J_ENABLED=false）",
        )
    else:
        try:
            graph_ok = container.graph_store.health_check()
            components["neo4j"] = HealthComponent(
                status="ok" if graph_ok else "error",
                detail="图谱连接正常" if graph_ok else "图谱连接失败",
            )
        except Exception as error:
            components["neo4j"] = HealthComponent(
                status="error",
                detail=f"连接失败：{error}",
            )

    overall = "ok"
    if any(
        component.status in ("error", "missing")
        for name, component in components.items()
        if name != "reranker_model" or settings.enable_rerank
    ):
        overall = "degraded"

    ablation = settings.to_ablation_config()
    agentic = settings.to_agentic_config()
    return HealthData(
        status=overall,
        components=components,
        ablation=ablation.as_dict(),
        agentic=agentic.as_dict(),
        config_fingerprint=config_fingerprint(ablation, agentic),
        trace_id=get_trace_id(),
    )
