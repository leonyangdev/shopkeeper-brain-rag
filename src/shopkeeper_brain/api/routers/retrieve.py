"""检索调试路由。

职责：提供可选的评测题面，返回分路召回、融合排序与最终上下文的完整明细，
供调试页定位「为什么这条没被召回」。

在分层中的位置：api/ 路由层。

设计要点：
- 答案生成、查询改写、HyDE 与自修正各自独立。只看检索时应关闭这四项。
- **返回全部候选而不是截断后的上下文**：调试的核心是看「第 11 名被谁
  挤掉了」，只给 Prompt 里的 5 条无法回答这个问题。
"""

from dataclasses import asdict
from time import perf_counter

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from shopkeeper_brain.api.deps import (
    ApiContainer,
    get_container,
    resolve_ablation,
    resolve_agentic,
)
from shopkeeper_brain.api.errors import ApiError, ok
from shopkeeper_brain.api.schemas import (
    ApiResponse,
    ErrorResponse,
    RetrievalQuestion,
    RetrieveData,
    RetrieveRequest,
    RetrieveStreamRequest,
)
from shopkeeper_brain.api.serializers import chunk_to_data
from shopkeeper_brain.api.stream.trace import retrieval_trace_stream
from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.ablation import AblationConfig, config_fingerprint
from shopkeeper_brain.evaluation.dataset import load_eval_set
from shopkeeper_brain.exceptions import EvaluationError
from shopkeeper_brain.pipeline.budget import RetrievalBudget
from shopkeeper_brain.utils.logging import get_logger, get_trace_id

logger = get_logger(__name__)

router = APIRouter(prefix="/retrieve", tags=["检索调试"])

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # nginx 看到这个头会关闭自身缓冲；没有它，阶段事件会被攒成整段才下发，
    # 画布就失去了「逐步点亮」的意义。
    "X-Accel-Buffering": "no",
}


@router.get(
    "/questions",
    response_model=ApiResponse[list[RetrievalQuestion]],
    summary="列出检索调试题目",
    responses={
        404: {"model": ErrorResponse, "description": "未配置可用的评测集"},
        503: {"model": ErrorResponse, "description": "评测集暂时不可读"},
    },
)
def list_retrieval_questions(container: ApiContainer = Depends(get_container)) -> dict:
    """按评测集原顺序返回选题所需的四个字段，无需加载检索模型。

    Args:
        container: 从当前服务配置读取评测集位置，保证页面与评测脚本同源。

    Returns:
        统一响应壳中的题号、题面、题型和开发集或测试集标记。仅选题不触发检索。

    Raises:
        ApiError: 评测集缺失或内容异常。前端仍可手工输入问题。
    """
    path = container.settings.eval_set_path
    if not path.is_file():
        raise ApiError(
            "QUESTIONS_NOT_FOUND", "未找到评测题库，请检查 EVAL_SET_PATH", 404
        )
    try:
        questions = load_eval_set(path)
    except (OSError, UnicodeError, EvaluationError) as error:
        # 解析错误可能包含文件路径或标注内容。浏览器只需要知道可以重试。
        logger.warning("调试题库读取失败", error_type=type(error).__name__)
        raise ApiError("QUESTIONS_UNAVAILABLE", "评测题库暂时不可用", 503) from error
    return ok(
        [
            RetrievalQuestion(
                id=item.question_id,
                question=item.question,
                dimension=item.dimension,
                split=item.split,
            ).model_dump()
            for item in questions
        ]
    )


def _resolve_budget(
    settings: Settings, ablation: AblationConfig, payload: RetrieveRequest
) -> RetrievalBudget:
    """与脚本共用预算规则，返回给前端的数值也取自同一个不可变对象。"""
    if payload.budget_mode == "evaluation":
        return RetrievalBudget.for_evaluation(settings, payload.top_k)
    return RetrievalBudget.for_query(settings, ablation, uniform_top_k=payload.top_k)


@router.post(
    "",
    response_model=ApiResponse[RetrieveData],
    summary="检索调试",
    description=(
        "执行一次完整检索（查询理解 → 多路召回 → 融合 → 精排 → 上下文截断），"
        "返回每一路的原始结果与最终排序。支持通过 `ablation` 临时覆盖消融开关，"
        "开关关闭时走明确降级路径（例如关闭精排则保持融合顺序）。"
        "本接口不生成答案。查询改写、HyDE 或自修正可能调用大模型。"
    ),
    responses={
        400: {"model": ErrorResponse, "description": "查询为空或开关组合非法"},
        502: {"model": ErrorResponse, "description": "召回或精排失败"},
        503: {"model": ErrorResponse, "description": "向量库不可用"},
    },
)
def retrieve(
    payload: RetrieveRequest,
    container: ApiContainer = Depends(get_container),
) -> dict:
    """执行检索并返回全过程。"""
    ablation = resolve_ablation(container.settings, payload.ablation)
    agentic = resolve_agentic(container.settings, payload.agentic)
    budget = _resolve_budget(container.settings, ablation, payload)
    pipeline = container.build_rag_pipeline(ablation, budget=budget, agentic=agentic)
    started = perf_counter()
    state = pipeline.retrieve(payload.query)
    elapsed_ms = (perf_counter() - started) * 1000

    data = RetrieveData(
        trace_id=state.trace_id,
        question=state.question,
        retrieval_query=state.retrieval_query,
        ablation=ablation.as_dict(),
        agentic=agentic.as_dict(),
        config_fingerprint=config_fingerprint(ablation, agentic),
        retrieval_budget=asdict(budget),
        elapsed_ms=round(elapsed_ms, 1),
        recall={
            str(source): [chunk_to_data(chunk) for chunk in chunks]
            for source, chunks in state.recall_results.items()
        },
        ranked_chunk_ids=list(state.ranked_chunk_ids),
        contexts=[chunk_to_data(chunk) for chunk in state.contexts],
        context_count=len(state.contexts),
        graph_paths=[path.as_readable() for path in state.graph_context],
    )
    logger.info(
        "检索调试完成",
        question_length=len(payload.query),
        elapsed_ms=round(elapsed_ms, 1),
        contexts=len(state.contexts),
        trace_id=get_trace_id(),
    )
    return ok(data.model_dump())


@router.post(
    "/stream",
    summary="检索调试（流式阶段事件）",
    description=(
        "与 `/retrieve` 执行同一条检索链路，但每完成一个阶段就推送一帧 SSE："
        "查询理解 → 各路召回（按完成顺序）→ 融合 → 精排 → 上下文 → 图谱增强 → "
        "完成；`generate=true` 时继续推送答案增量与最终答案。"
        "调试页据此按真实进度点亮画布节点，并能看到融合后、精排后的中间结果。"
    ),
    responses={
        400: {"model": ErrorResponse, "description": "查询为空或开关组合非法"},
        502: {"model": ErrorResponse, "description": "召回或精排失败"},
        503: {"model": ErrorResponse, "description": "向量库不可用"},
    },
)
async def retrieve_stream(
    payload: RetrieveStreamRequest,
    container: ApiContainer = Depends(get_container),
) -> StreamingResponse:
    """执行检索并按阶段流式返回事件。"""
    ablation = resolve_ablation(container.settings, payload.ablation)
    agentic = resolve_agentic(container.settings, payload.agentic)
    budget = _resolve_budget(container.settings, ablation, payload)
    pipeline = container.build_rag_pipeline(ablation, budget=budget, agentic=agentic)
    fingerprint = config_fingerprint(ablation, agentic)
    trace_id = get_trace_id()
    logger.info(
        "检索调试流式开始",
        question_length=len(payload.query),
        generate=payload.generate,
        config_fingerprint=fingerprint,
        trace_id=trace_id,
    )
    events = pipeline.stream_trace(
        payload.query,
        trace_id=trace_id,
        generate=payload.generate,
    )
    return StreamingResponse(
        retrieval_trace_stream(
            events,
            trace_id=trace_id,
            ablation=ablation.as_dict(),
            agentic=agentic.as_dict(),
            config_fingerprint=fingerprint,
            retrieval_budget=asdict(budget),
        ),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )
