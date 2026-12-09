"""RAGAS 生成质量评测。

职责：把「问答链路实际产出的答案 + 送进 Prompt 的上下文」整理成评分样本，
调用 RAGAS 四个指标（faithfulness / answer relevancy / context precision /
context recall），并汇总成可直接写进报告的字典。

在分层中的位置：能力层 evaluation 的评分模块。它只通过 `AnsweringPipeline`
协议依赖「能回答问题」这件事，不认识 RAGPipeline 的具体装配 —— 装配是
`scripts/evaluate.py` 的职责。

设计要点：
- **检索指标与生成指标分开统计**：Recall 衡量「找没找到」，RAGAS 衡量
  「答得好不好」。同一个 Recall 可以对应大量幻觉答案，两者不能互相替代。
- **拒答题不进入 faithfulness / answer relevancy 的分母**：拒答文案是一句
  固定的中文提示，与上下文无关，faithfulness 恒为 1。把它算进去会把均值
  抬高，掩盖真正需要关注的低分答案。拒答率单独统计，out_of_scope 维度
  的拒答率另行汇报。
- **context precision / recall 只在有参考答案的题上计算**：`out_of_scope`
  没有参考答案，硬算只会得到 0 或随机值。上下文为空的题直接记 0 分，
  不调用裁判 —— 这是确定性结论，花 LLM 的钱买不到新信息。
- **裁判与生成分开配置**：同一模型既生成又评分会系统性偏袒自己的输出。
  默认复用同一模型是为了开箱可用，但配置项允许换成另一家。
- **温度固定 0 + 磁盘缓存**：调优前后对比时，指标差异必须来自系统改动，
  而不是裁判随机性。
"""

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any, Protocol

import instructor
import openai
from ragas.cache import DiskCacheBackend
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.embedding.base import BaseEmbedder
from shopkeeper_brain.evaluation.dataset import EvalQuestion
from shopkeeper_brain.exceptions import ConfigError, ShopkeeperBrainError
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 指标名与报告字段一一对应。顺序固定，Markdown 表格与前端卡片都按它渲染，
# 调换顺序会改变读者对「主指标」的直觉。
METRIC_NAMES: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)

METRIC_LABELS: dict[str, str] = {
    "faithfulness": "忠实度",
    "answer_relevancy": "答案相关性",
    "context_precision": "上下文精确率",
    "context_recall": "上下文召回率",
}


class AnsweredState(Protocol):
    """评测只关心状态里的两件事：答案与真正送进 Prompt 的上下文。"""

    answer: Answer | None
    contexts: tuple[RetrievedChunk, ...]


class AnsweringPipeline(Protocol):
    """能回答问题的流水线。

    用协议而不是导入 `RAGPipeline`：能力层不能反向依赖 pipeline，
    否则「evaluation 依赖 pipeline、pipeline 又依赖 evaluation 的契约」
    会形成环。结构化类型让调用方无需继承即可满足。
    """

    def ask(self, question: str) -> AnsweredState:
        """回答问题并返回带答案的状态。"""
        ...


@dataclass(frozen=True)
class RagasSample:
    """一道题的评分样本。

    Args:
        question_id: 题号。
        dimension: 题目维度，用于分维度汇总。
        question: 题面。
        answer: 系统答案正文。调用失败时为空。
        contexts: 送进 Prompt 的上下文原文（不是 chunk ID）。RAGAS 需要
            文本本身做判断，传 ID 没有意义。
        context_chunk_ids: 对应的切片 ID，便于回溯到原文；不参与评分。
        reference: 参考答案。`out_of_scope` 为空，此时跳过上下文指标。
        answered: 是否作答。拒答与调用失败都为 False。
        refused: 是否由系统主动拒答（区别于调用失败）。
        refused_reason: 拒答原因，便于判断「该拒还是漏拒」。
        latency_ms: 端到端耗时，用于报告回答成本。
        error: 调用失败时的错误信息。
    """

    question_id: str
    dimension: str
    question: str
    answer: str
    contexts: tuple[str, ...]
    context_chunk_ids: tuple[str, ...]
    reference: str
    answered: bool
    refused: bool
    refused_reason: str
    latency_ms: float
    error: str = ""


@dataclass(frozen=True)
class RagasSampleResult:
    """单题的四项指标得分。

    Args:
        sample: 评分样本。
        scores: 指标名 → 分数（0~1）。`None` 表示该指标不适用或计算失败。
        errors: 指标名 → 失败原因。空字典表示全部成功。
    """

    sample: RagasSample
    scores: dict[str, float | None]
    errors: dict[str, str]


class BgeRagasEmbedding(BaseRagasEmbedding):
    """把本地 BGE-M3 适配成 RAGAS 的 embedding 契约。

    为什么需要适配：RAGAS 0.4 的 answer relevancy 要用向量余弦相似度比较
    「由答案反推的问题」与「原始问题」。它默认走 OpenAI embedding API，
    而本项目 embedding 全部本地跑，既没有该 API，也不应为了评测把语料
    发到外部服务。适配层只做一件事：把 `embed_text` 转成单条稠密向量。
    """

    def __init__(self, embedder: BaseEmbedder) -> None:
        super().__init__(cache=None)
        self._embedder = embedder

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        """单条文本 → 稠密向量。"""
        batch = self._embedder.embed_query(text)
        return list(batch.dense_vectors[0])

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        """异步版本。

        BGE-M3 是同步的本地推理，放在线程里跑，避免阻塞事件循环 ——
        否则并发评分的 LLM 请求会全部串行等待 embedding。
        """
        return await asyncio.to_thread(self.embed_text, text)

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        """批量版本，复用 embed_documents 的批处理能力。"""
        if not texts:
            return []
        batch = self._embedder.embed_documents(list(texts))
        return [list(vector) for vector in batch.dense_vectors]


def build_judge(settings: Settings) -> Any:
    """构造 RAGAS 裁判模型。

    Args:
        settings: 全局配置。裁判模型、温度、输出上限与缓存目录都来自这里。

    Returns:
        RAGAS 要求的 instructor LLM 实例。

    Raises:
        ConfigError: 未配置 LLM API Key 或 base_url。评测没有裁判无法进行，
            与其在第一次调用时抛出一堆网络错误，不如提前给出明确提示。
    """
    if not settings.llm_api_key or not settings.llm_base_url:
        raise ConfigError("RAGAS 评测需要配置 LLM_API_KEY 与 LLM_BASE_URL")

    # 共享 httpx 代理环境变量已在 Settings.apply_huggingface_env 中处理，
    # 这里只需保证 base_url 与生成链路一致。
    client = openai.AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=settings.llm_timeout_seconds,
    )
    cache = DiskCacheBackend(cache_dir=str(settings.ragas_cache_dir))
    return llm_factory(
        settings.ragas_judge_model or settings.llm_model,
        client=client,
        # JSON 模式而非 tool calling：不少 OpenAI 兼容端点（本项目用的
        # 就是这类）工具调用支持不完整，JSON 输出更稳。
        mode=instructor.Mode.JSON,
        temperature=settings.ragas_judge_temperature,
        max_tokens=settings.ragas_judge_max_tokens,
        seed=settings.ragas_seed,
        cache=cache,
    )


class RagasScorer:
    """四个指标的评分器。

    为什么包装成类而不是四个函数：指标实例持有裁判与 Prompt，构造一次
    即可复用；同时把「什么情况下跳过某个指标」的规则收敛在一处，
    避免脚本与报告各自判断一遍。
    """

    def __init__(self, judge: Any, embeddings: BaseRagasEmbedding) -> None:
        """初始化四个指标。

        Args:
            judge: `build_judge` 返回的裁判模型。
            embeddings: 本地 embedding 适配器，只有 answer relevancy 用得到。
        """
        self._faithfulness = Faithfulness(llm=judge)
        self._answer_relevancy = AnswerRelevancy(llm=judge, embeddings=embeddings)
        self._context_precision = ContextPrecision(llm=judge)
        self._context_recall = ContextRecall(llm=judge)

    async def score_sample(self, sample: RagasSample) -> RagasSampleResult:
        """给单道题打分。

        各指标的适用条件见模块 docstring。任何一项失败只记错误，不影响
        其余指标 —— 一次裁判超时不该让整道题从报告里消失。

        Args:
            sample: 评分样本。

        Returns:
            带四项分数与错误信息的样本结果。
        """
        scores: dict[str, float | None] = dict.fromkeys(METRIC_NAMES)
        errors: dict[str, str] = {}

        if sample.error:
            return RagasSampleResult(sample=sample, scores=scores, errors=errors)

        contexts = list(sample.contexts)

        if sample.answered and contexts:
            await self._attempt(
                "faithfulness",
                self._faithfulness.ascore(
                    user_input=sample.question,
                    response=sample.answer,
                    retrieved_contexts=contexts,
                ),
                scores,
                errors,
            )
            await self._attempt(
                "answer_relevancy",
                self._answer_relevancy.ascore(
                    user_input=sample.question,
                    response=sample.answer,
                ),
                scores,
                errors,
            )

        # 上下文指标衡量检索质量，与「是否作答」无关：拒答时上下文仍可能
        # 覆盖了参考答案，漏召回的结论必须被看见。
        if sample.reference:
            if not contexts:
                # 没有上下文时 RAGAS 会因空列表报错或给出无意义分数。
                # 空上下文等价于「一段证据都没找到」，直接记 0。
                scores["context_precision"] = 0.0
                scores["context_recall"] = 0.0
            else:
                await self._attempt(
                    "context_precision",
                    self._context_precision.ascore(
                        user_input=sample.question,
                        reference=sample.reference,
                        retrieved_contexts=contexts,
                    ),
                    scores,
                    errors,
                )
                await self._attempt(
                    "context_recall",
                    self._context_recall.ascore(
                        user_input=sample.question,
                        retrieved_contexts=contexts,
                        reference=sample.reference,
                    ),
                    scores,
                    errors,
                )

        return RagasSampleResult(sample=sample, scores=scores, errors=errors)

    async def score_all(
        self,
        samples: list[RagasSample],
        *,
        concurrency: int = 4,
    ) -> list[RagasSampleResult]:
        """并发给一批样本打分。

        Args:
            samples: 评分样本。
            concurrency: 同时在跑的最大样本数。每道题内部还有若干次裁判
                调用，所以样本级并发不宜再乘一个倍数。

        Returns:
            与输入等长的结果，顺序保持一致（日志与报告按题号对齐）。
        """
        semaphore = asyncio.Semaphore(max(1, concurrency))
        completed = 0
        total = len(samples)

        async def run(sample: RagasSample) -> RagasSampleResult:
            nonlocal completed
            async with semaphore:
                result = await self.score_sample(sample)
            completed += 1
            logger.info(
                "RAGAS 评分进度",
                index=completed,
                total=total,
                question_id=sample.question_id,
                scores={key: value for key, value in result.scores.items()},
                errors=sorted(result.errors),
            )
            return result

        return list(await asyncio.gather(*(run(sample) for sample in samples)))

    @staticmethod
    async def _attempt(
        name: str,
        coroutine: Any,
        scores: dict[str, float | None],
        errors: dict[str, str],
    ) -> None:
        """执行一个指标并记录结果或错误。"""
        try:
            result = await coroutine
            scores[name] = float(result.value)
        except Exception as error:
            # 这里刻意捕获宽泛异常：裁判侧可能抛 Pydantic 校验错、HTTP 错误、
            # 超时，逐个枚举既不全也会随 ragas 版本变化。吞掉后写入 errors，
            # 报告里「scored < total」会如实暴露失败，不会被静默忽略。
            errors[name] = f"{type(error).__name__}: {error}"
            logger.warning("RAGAS 指标计算失败", metric=name, error=str(error))


def collect_samples(
    pipeline: AnsweringPipeline,
    questions: list[EvalQuestion],
) -> list[RagasSample]:
    """逐题跑问答链路，整理成评分样本。

    Args:
        pipeline: 已装配好的问答流水线。
        questions: 待评测题目。

    Returns:
        与题目等长的样本列表。

    Raises:
        ShopkeeperBrainError: 不抛出。单题调用失败会被记录为 `error` 样本，
            因为「模型偶发空响应」也是评测结果的一部分，不应中断整批。
    """
    samples: list[RagasSample] = []
    total = len(questions)
    for index, question in enumerate(questions, start=1):
        started = time.perf_counter()
        try:
            state = pipeline.ask(question.question)
            answer = state.answer
            if answer is None:
                raise ShopkeeperBrainError("问答链路没有产出答案")
            sample = RagasSample(
                question_id=question.question_id,
                dimension=question.dimension,
                question=question.question,
                answer=answer.text,
                contexts=tuple(chunk.text for chunk in state.contexts),
                context_chunk_ids=tuple(chunk.chunk_id for chunk in state.contexts),
                reference=question.reference_answer,
                answered=not answer.is_refused,
                refused=answer.is_refused,
                refused_reason=answer.refused_reason,
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
            )
        except ShopkeeperBrainError as error:
            logger.error(
                "问答调用失败",
                question_id=question.question_id,
                error=str(error),
            )
            sample = RagasSample(
                question_id=question.question_id,
                dimension=question.dimension,
                question=question.question,
                answer="",
                contexts=(),
                context_chunk_ids=(),
                reference=question.reference_answer,
                answered=False,
                refused=False,
                refused_reason="",
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                error=f"{type(error).__name__}: {error}",
            )
        samples.append(sample)
        logger.info(
            "生成进度",
            index=index,
            total=total,
            question_id=question.question_id,
            dimension=question.dimension,
            answered=sample.answered,
            contexts=len(sample.contexts),
            latency_ms=sample.latency_ms,
        )
    return samples


def summarize_ragas(
    results: list[RagasSampleResult],
) -> dict[str, Any]:
    """汇总四项指标的均值、分维度表现、拒答率与错误数。

    Args:
        results: 各题评分结果。

    Returns:
        可直接 JSON 序列化的汇总字典。均值只对非 `None` 的分数取平均，
        同时给出 `scored` 与 `skipped`，让读者知道均值的分母有多可信。
    """
    total = len(results)
    if not total:
        return {
            "questions": 0,
            "answered": 0,
            "refused": 0,
            "errors": 0,
            "metrics": {
                name: {"mean": 0.0, "scored": 0, "skipped": 0} for name in METRIC_NAMES
            },
            "by_dimension": {},
            "refusal": {"rate": 0.0, "out_of_scope_rate": 0.0},
            "latency_ms": {"mean": 0.0, "p50": 0.0, "p95": 0.0},
        }

    samples = [result.sample for result in results]
    out_of_scope = [sample for sample in samples if sample.dimension == "out_of_scope"]
    dimensions = sorted({sample.dimension for sample in samples})
    latencies = [sample.latency_ms for sample in samples]

    return {
        "questions": total,
        "answered": sum(sample.answered for sample in samples),
        "refused": sum(sample.refused for sample in samples),
        "errors": sum(bool(sample.error) for sample in samples),
        "metrics": {name: _aggregate_metric(results, name) for name in METRIC_NAMES},
        "by_dimension": {
            dimension: {
                "questions": len(
                    [sample for sample in samples if sample.dimension == dimension]
                ),
                "metrics": {
                    name: _aggregate_metric(
                        [
                            result
                            for result in results
                            if result.sample.dimension == dimension
                        ],
                        name,
                    )
                    for name in METRIC_NAMES
                },
            }
            for dimension in dimensions
        },
        "refusal": {
            "rate": round(sum(sample.refused for sample in samples) / total, 4),
            "out_of_scope_questions": len(out_of_scope),
            # out_of_scope 的拒答率是阶段 7 的验收项之一，单独给出，
            # 避免被其它维度的低拒答率稀释。
            "out_of_scope_rate": (
                round(
                    sum(sample.refused for sample in out_of_scope) / len(out_of_scope),
                    4,
                )
                if out_of_scope
                else 0.0
            ),
        },
        "latency_ms": {
            "mean": round(sum(latencies) / total, 1),
            "p50": round(_percentile(latencies, 0.50), 1),
            "p95": round(_percentile(latencies, 0.95), 1),
        },
    }


def serialize_results(results: list[RagasSampleResult]) -> list[dict[str, Any]]:
    """把评分结果转成报告里的明细行。

    明细保留问题与答案原文：只看均分无法判断「哪道题拉低了忠实度」，
    而重新跑一遍既花钱又可能得到不同答案。报告自带证据才能复盘。
    """
    return [
        {
            "id": result.sample.question_id,
            "dimension": result.sample.dimension,
            "question": result.sample.question,
            "answer": result.sample.answer,
            "reference_answer": result.sample.reference,
            "contexts": len(result.sample.contexts),
            "context_chunk_ids": list(result.sample.context_chunk_ids),
            "answered": result.sample.answered,
            "refused": result.sample.refused,
            "refused_reason": result.sample.refused_reason,
            "latency_ms": result.sample.latency_ms,
            "error": result.sample.error,
            "scores": result.scores,
            "metric_errors": result.errors,
        }
        for result in results
    ]


def _aggregate_metric(
    results: list[RagasSampleResult],
    name: str,
) -> dict[str, Any]:
    """汇总单个指标：均值、有效题数与跳过题数。"""
    values = [
        result.scores[name] for result in results if result.scores.get(name) is not None
    ]
    scored = len(values)
    return {
        "mean": round(sum(values) / scored, 4) if scored else 0.0,
        "scored": scored,
        "skipped": len(results) - scored,
    }


def _percentile(values: list[float], ratio: float) -> float:
    """线性插值分位数，与 `evaluation/report.py` 的定义保持一致。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * ratio
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight
