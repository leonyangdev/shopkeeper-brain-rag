"""FastAPI 应用工厂。

职责：创建应用、注册中间件与异常处理、挂载路由，并配置 OpenAPI 文档。

在分层中的位置：api/ 的最外层入口。`uvicorn shopkeeper_brain.api.app:app`
启动的就是本模块末尾的实例。

设计要点：
- **用工厂而不是模块级路由注册堆叠**：测试可以 `create_app(container=...)`
  得到互不污染的应用实例，也便于未来按环境调整 CORS 或文档开关。
- **启动阶段不加载模型**：`ApiContainer` 是惰性的。这样 Milvus 未启动时
  `/docs` 仍可访问，健康检查能明确报告哪个依赖没就绪。
- **OpenAPI 的 tags 顺序即文档分组顺序**：按「用户旅程」排列 ——
  先健康检查，再文档管理，最后问答与调试。
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from shopkeeper_brain.api.deps import ApiContainer
from shopkeeper_brain.api.errors import register_exception_handlers
from shopkeeper_brain.api.middleware import RequestLogMiddleware
from shopkeeper_brain.api.routers import (
    chat,
    conversations,
    documents,
    health,
    metrics,
    retrieve,
)
from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.core.ablation import config_fingerprint
from shopkeeper_brain.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

OPENAPI_TAGS = [
    {
        "name": "健康检查",
        "description": "服务与依赖组件状态。不加载模型，可高频调用。",
    },
    {
        "name": "文档管理",
        "description": "上传 PDF、查看索引进度、分页列表与删除。",
    },
    {
        "name": "问答",
        "description": "AI SDK UI Message Stream 协议的流式问答接口。",
    },
    {
        "name": "检索调试",
        "description": "查看各路召回、融合与精排全过程，支持实时切换消融开关。",
    },
    {
        "name": "对话记录",
        "description": "对话会话与消息的持久化读写，供侧边栏历史列表使用。",
    },
    {
        "name": "指标报告",
        "description": "汇总历次评测的检索与生成指标，只读已归档报告。",
    },
]

API_DESCRIPTION = """掌柜智库 RAG 服务。

面向企业 IT 设备与测量仪器说明书的检索增强问答系统。

- **问答接口**输出 AI SDK UI Message Stream Protocol（SSE），
  前端 `useChat` 可直接消费，引用通过 `data-citations` 数据部件下发。
- **检索调试接口**返回分路召回与最终排序的完整明细，并支持
  通过 `ablation` 临时覆盖消融开关做单一变量实验。
- 所有错误统一返回 `{code, message, trace_id}`，可用 `trace_id`
  在服务端日志中找回整条请求链路。
"""


def create_app(
    settings: Settings | None = None,
    *,
    container: ApiContainer | None = None,
) -> FastAPI:
    """创建 FastAPI 应用。

    Args:
        settings: 配置。省略时读取全局单例。
        container: 依赖容器。测试可注入替身；省略时按配置新建。

    Returns:
        配置完成的应用实例。
    """
    resolved = settings or get_settings()
    configure_logging(resolved.log_level, resolved.log_json)
    resolved.apply_huggingface_env()
    resolved_container = container or ApiContainer(resolved)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "API 服务启动",
            milvus_uri=resolved.milvus_uri,
            collection=resolved.milvus_collection,
            config_fingerprint=config_fingerprint(
                resolved.to_ablation_config(), resolved.to_agentic_config()
            ),
        )
        yield
        app.state.container.close()

    app = FastAPI(
        title=resolved.api_title,
        version=resolved.api_version,
        description=API_DESCRIPTION,
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
    )
    app.state.container = resolved_container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.cors_origin_list,
        # 局域网 IP 无法穷举，用私有网段正则兜住；公网来源仍走 allow_origins。
        allow_origin_regex=resolved.cors_origin_regex or None,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Trace-Id"],
    )
    app.add_middleware(RequestLogMiddleware)
    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(documents.router, prefix="/api/v1")
    app.include_router(chat.router, prefix="/api/v1")
    app.include_router(retrieve.router, prefix="/api/v1")
    app.include_router(conversations.router, prefix="/api/v1")
    app.include_router(metrics.router, prefix="/api/v1")
    return app


app = create_app()
