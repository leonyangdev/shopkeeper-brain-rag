"""指标看板路由。

职责：返回前端 ECharts 页面所需的全部评测数据。

在分层中的位置：api/ 路由层，取数逻辑在能力层
`evaluation/dashboard.py`，这里只做「读目录 → 返回统一壳 → 翻译异常」。

设计要点：
- **同步 `def`**：读文件是阻塞操作，写成 `async def` 会占住事件循环。
- **不触发评测**：接口只读已有报告。刷新页面就重跑一次检索既慢又会让
  指标随机器状态漂移，看板必须是「已归档结果」的只读视图。
"""

from fastapi import APIRouter, Depends

from shopkeeper_brain.api.deps import ApiContainer, get_container
from shopkeeper_brain.api.errors import ApiError, ok
from shopkeeper_brain.api.schemas import ApiResponse, ErrorResponse, MetricsData
from shopkeeper_brain.evaluation.dashboard import build_dashboard

router = APIRouter(prefix="/metrics", tags=["指标报告"])


@router.get(
    "",
    response_model=ApiResponse[MetricsData],
    summary="指标看板数据",
    description=(
        "汇总 v2.0 至今的检索指标、消融增益、分维度表现、延迟与生成行为，"
        "以及阶段 7 的 RAGAS 生成质量逐轮结果（忠实度、答案相关性、"
        "上下文精确率与召回率）。数据只读，不会触发评测。"
    ),
    responses={
        404: {"model": ErrorResponse, "description": "没有任何评测报告"},
        503: {"model": ErrorResponse, "description": "评测目录不可读"},
    },
)
def get_metrics(container: ApiContainer = Depends(get_container)) -> dict:
    """返回指标看板数据。"""
    eval_dir = container.settings.eval_dir
    if not eval_dir.exists():
        raise ApiError(
            "METRICS_NOT_FOUND",
            f"评测目录不存在：{eval_dir}，先运行 scripts/eval_retrieval.py",
            404,
        )
    return ok(build_dashboard(eval_dir))
