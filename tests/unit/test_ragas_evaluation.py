"""RAGAS 评分规则与报告渲染的单元测试。

重点验证「什么题参与哪个指标」这条规则：拒答题不拉高忠实度、
out_of_scope 不评上下文指标、空上下文直接记 0 而不调用裁判。
这些规则一旦写错，报告分数会系统性失真，且很难从均值上看出来。
"""

import asyncio
from types import SimpleNamespace
from typing import Any

from shopkeeper_brain.config.settings import get_settings
from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import AnswerStatus, RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.evaluation.dataset import EvalQuestion
from shopkeeper_brain.evaluation.ragas_runner import (
    BgeRagasEmbedding,
    RagasSample,
    RagasScorer,
    collect_samples,
    serialize_results,
    summarize_ragas,
)
from shopkeeper_brain.evaluation.report import (
    build_ragas_report,
    format_ragas_comparison,
    format_ragas_markdown,
)
from shopkeeper_brain.exceptions import ShopkeeperBrainError


class _MetricStub:
    """替代真实 RAGAS 指标：记录调用参数并返回固定分数。"""

    def __init__(self, value: float = 0.9) -> None:
        self.value = value
        self.calls: list[dict[str, Any]] = []

    async def ascore(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(value=self.value)


class _FailingMetric:
    """模拟裁判失败。"""

    async def ascore(self, **kwargs: Any) -> SimpleNamespace:
        raise RuntimeError("裁判超时")


def _scorer(
    *,
    faithfulness: float = 0.9,
    relevancy: float = 0.8,
    precision: float = 0.7,
    recall: float = 0.6,
) -> tuple[RagasScorer, dict[str, Any]]:
    """绕过 __init__ 构造评分器，注入替身指标。"""
    scorer = object.__new__(RagasScorer)
    stubs = {
        "faithfulness": _MetricStub(faithfulness),
        "answer_relevancy": _MetricStub(relevancy),
        "context_precision": _MetricStub(precision),
        "context_recall": _MetricStub(recall),
    }
    scorer._faithfulness = stubs["faithfulness"]  # type: ignore[attr-defined]
    scorer._answer_relevancy = stubs["answer_relevancy"]  # type: ignore[attr-defined]
    scorer._context_precision = stubs["context_precision"]  # type: ignore[attr-defined]
    scorer._context_recall = stubs["context_recall"]  # type: ignore[attr-defined]
    return scorer, stubs


def _sample(
    *,
    question_id: str = "q001",
    dimension: str = "single_hop",
    answered: bool = True,
    refused: bool = False,
    contexts: tuple[str, ...] = ("G540 最大支持 64GB 内存。",),
    reference: str = "G540 最大支持 64GB 内存。",
    error: str = "",
) -> RagasSample:
    return RagasSample(
        question_id=question_id,
        dimension=dimension,
        question="G540 支持多大内存？",
        answer="最大 64GB。[1]" if answered else "根据现有资料无法回答。",
        contexts=contexts,
        context_chunk_ids=tuple(f"c{index}" for index in range(len(contexts))),
        reference=reference,
        answered=answered,
        refused=refused,
        refused_reason="检索未返回相关切片" if refused else "",
        latency_ms=1200.0,
        error=error,
    )


def test_answered_sample_scores_four_metrics() -> None:
    """作答且有参考答案时，四项指标都要计算。"""
    scorer, stubs = _scorer()

    result = asyncio.run(scorer.score_sample(_sample()))

    assert result.scores == {
        "faithfulness": 0.9,
        "answer_relevancy": 0.8,
        "context_precision": 0.7,
        "context_recall": 0.6,
    }
    assert all(stub.calls for stub in stubs.values())
    assert result.errors == {}


def test_refused_answer_skips_answer_metrics_but_keeps_context() -> None:
    """拒答不评忠实度与相关性，但检索质量仍要评。"""
    scorer, stubs = _scorer()

    result = asyncio.run(scorer.score_sample(_sample(answered=False, refused=True)))

    assert result.scores["faithfulness"] is None
    assert result.scores["answer_relevancy"] is None
    assert result.scores["context_precision"] == 0.7
    assert result.scores["context_recall"] == 0.6
    assert not stubs["faithfulness"].calls
    assert not stubs["answer_relevancy"].calls


def test_out_of_scope_without_reference_skips_context_metrics() -> None:
    """没有参考答案时不能计算上下文指标，否则会凭空造出一个 0 分。"""
    scorer, _ = _scorer()

    result = asyncio.run(
        scorer.score_sample(
            _sample(dimension="out_of_scope", reference="", contexts=("无关内容",))
        )
    )

    assert result.scores["context_precision"] is None
    assert result.scores["context_recall"] is None
    assert result.scores["faithfulness"] == 0.9


def test_empty_contexts_score_zero_without_calling_judge() -> None:
    """空上下文是确定性的漏召回，直接记 0，不花裁判的钱。"""
    scorer, stubs = _scorer()

    result = asyncio.run(scorer.score_sample(_sample(contexts=(), answered=False)))

    assert result.scores["context_precision"] == 0.0
    assert result.scores["context_recall"] == 0.0
    assert not stubs["context_precision"].calls
    assert not stubs["context_recall"].calls


def test_error_sample_scores_nothing() -> None:
    """调用失败的题不参与任何指标。"""
    scorer, _ = _scorer()

    result = asyncio.run(scorer.score_sample(_sample(error="GenerationError: 空响应")))

    assert all(value is None for value in result.scores.values())


def test_metric_failure_is_recorded_not_raised() -> None:
    """单个指标失败只记错误，其余指标照常返回。"""
    scorer, _ = _scorer()
    scorer._faithfulness = _FailingMetric()  # type: ignore[attr-defined]

    result = asyncio.run(scorer.score_sample(_sample()))

    assert result.scores["faithfulness"] is None
    assert "RuntimeError" in result.errors["faithfulness"]
    assert result.scores["context_recall"] == 0.6


def test_summarize_skips_none_and_separates_out_of_scope_refusal() -> None:
    """均值只对有效分取平均；out_of_scope 拒答率单独统计。"""
    results = [
        SimpleNamespace(
            sample=_sample(question_id="q001"),
            scores={
                "faithfulness": 1.0,
                "answer_relevancy": 0.8,
                "context_precision": 0.6,
                "context_recall": 0.4,
            },
            errors={},
        ),
        SimpleNamespace(
            sample=_sample(question_id="q002", answered=False, refused=True),
            scores={
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": 0.4,
                "context_recall": 0.2,
            },
            errors={},
        ),
        SimpleNamespace(
            sample=_sample(
                question_id="q003",
                dimension="out_of_scope",
                answered=False,
                refused=True,
                reference="",
            ),
            scores={
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": 0.0,
                "context_recall": 0.0,
            },
            errors={},
        ),
    ]

    summary = summarize_ragas(results)  # type: ignore[arg-type]

    assert summary["questions"] == 3
    assert summary["refused"] == 2
    assert summary["metrics"]["faithfulness"] == {
        "mean": 1.0,
        "scored": 1,
        "skipped": 2,
    }
    assert summary["metrics"]["context_recall"]["mean"] == 0.2
    assert summary["refusal"]["out_of_scope_rate"] == 1.0
    assert summary["by_dimension"]["out_of_scope"]["questions"] == 1


class _FakePipeline:
    """按题号返回预设结果或抛错。"""

    def __init__(self, outcomes: dict[str, Any]) -> None:
        self._outcomes = outcomes
        self.questions: list[str] = []

    def ask(self, question: str) -> Any:
        self.questions.append(question)
        outcome = self._outcomes[question]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _chunk(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=0.9,
        source=RecallSource.DENSE,
        metadata=ChunkMetadata(chunk_id=chunk_id, doc_id="doc", chunk_index=0),
    )


def _question(question_id: str, text: str) -> EvalQuestion:
    return EvalQuestion(
        question_id=question_id,
        question=text,
        dimension="single_hop",
        difficulty="easy",
        answerable=True,
        expected_doc_ids=("doc",),
        expected_chunk_ids=("c1",),
        reference_answer="最大 64GB。",
        split="dev",
    )


def test_collect_samples_records_answer_refusal_and_error() -> None:
    """三类结果都要落成样本，且调用失败不中断整批。"""
    pipeline = _FakePipeline(
        {
            "问题一": SimpleNamespace(
                answer=Answer(text="64GB [1]", status=AnswerStatus.ANSWERED),
                contexts=(_chunk("c1", "最多 64GB"),),
            ),
            "问题二": SimpleNamespace(
                answer=Answer(text="无法回答", status=AnswerStatus.REFUSED),
                contexts=(),
            ),
            "问题三": ShopkeeperBrainError("模型空响应"),
        }
    )

    samples = collect_samples(
        pipeline,  # type: ignore[arg-type]
        [
            _question("q001", "问题一"),
            _question("q002", "问题二"),
            _question("q003", "问题三"),
        ],
    )

    assert [sample.answered for sample in samples] == [True, False, False]
    assert samples[1].refused is True
    assert samples[2].error.startswith("ShopkeeperBrainError")
    assert samples[0].contexts == ("最多 64GB",)
    assert samples[0].context_chunk_ids == ("c1",)


class _FakeEmbedder:
    """只实现评测用到的两个方法。"""

    def embed_query(self, text: str) -> Any:
        return SimpleNamespace(dense_vectors=((0.5, 0.6),))

    def embed_documents(self, texts: list[str]) -> Any:
        return SimpleNamespace(
            dense_vectors=tuple((float(index), 0.0) for index, _ in enumerate(texts))
        )


def test_bge_embedding_adapter_sync_and_async() -> None:
    """适配器要把单条文本转成稠密向量，并提供异步版本。"""
    adapter = BgeRagasEmbedding(_FakeEmbedder())  # type: ignore[arg-type]

    assert adapter.embed_text("a") == [0.5, 0.6]
    assert asyncio.run(adapter.aembed_text("a")) == [0.5, 0.6]
    assert adapter.embed_texts(["a", "b"]) == [[0.0, 0.0], [1.0, 0.0]]


def _report_dict() -> dict[str, object]:
    """构造一份最小报告，用于渲染测试。"""
    results = [
        SimpleNamespace(
            sample=_sample(question_id="q001"),
            scores={
                "faithfulness": 0.5,
                "answer_relevancy": 0.55,
                "context_precision": 0.9,
                "context_recall": 0.9,
            },
            errors={},
        )
    ]
    summary = summarize_ragas(results)  # type: ignore[arg-type]
    settings = get_settings()
    ablation = AblationConfig()
    return build_ragas_report(
        tag="round1",
        split="dev",
        eval_set_path=settings.eval_set_path,
        ablation=ablation,
        agentic=settings.to_agentic_config(),
        summary=summary,
        samples=serialize_results(results),  # type: ignore[arg-type]
        judge={"model": "judge", "temperature": 0.0, "seed": 7},
        pipeline_config={"context_top_k": 8, "system_prompt_sha1": "abc"},
        change="上下文 5 → 8",
    )


def test_markdown_and_comparison_render_rounds() -> None:
    """Markdown 要写出指标、拒答率与低分题；对比表按轮次排列。"""
    report = _report_dict()

    markdown = format_ragas_markdown(report)
    assert "忠实度" in markdown
    assert "0.5000" in markdown
    assert "本轮改动：上下文 5 → 8" in markdown
    # 忠实度 0.5 低于 0.6，应出现在低分题表格里。
    assert "q001" in markdown

    baseline = {**report, "tag": "round0", "change": ""}
    comparison = format_ragas_comparison([baseline, report])
    assert "| 忠实度 |" in comparison
    assert "round0" in comparison and "round1" in comparison
    assert "上下文 5 → 8" in comparison
