"""检索调试流式接口的契约测试。

用替身流水线产出真实的阶段事件，验证「帧类型与顺序」：调试页画布完全依赖
这些帧点亮节点，字段名或顺序错了会表现为「节点不亮」而不是报错。
"""

import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from shopkeeper_brain.api.app import create_app
from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.core.answer import Answer, Citation
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.exceptions import RetrievalError
from shopkeeper_brain.generation.generator import AnswerFinished, AnswerTextDelta
from shopkeeper_brain.pipeline.rag import (
    ContextsBuilt,
    FusionCompleted,
    GraphAugmented,
    QueryUnderstood,
    RAGState,
    RecallCompleted,
    RerankCompleted,
    RetrievalCompleted,
)


def make_chunk() -> RetrievedChunk:
    """构造一条最小召回结果。"""
    return RetrievedChunk(
        chunk_id="c1",
        text="内存安装步骤：拆后盖，插入内存条。",
        score=0.88,
        source=RecallSource.DENSE,
        metadata=ChunkMetadata(
            chunk_id="c1",
            doc_id="doc-1",
            chunk_index=0,
            file_name="manual.pdf",
            page_no=3,
            heading_path="第 2 章 > 内存",
        ),
        rank=1,
    )


class FakeTracePipeline:
    """检索调试流水线替身：按固定顺序产出阶段事件。"""

    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail

    def stream_trace(
        self,
        question: str,
        *,
        trace_id: str = "",
        generate: bool = True,
    ) -> Iterator[object]:
        if self._fail:
            raise RetrievalError("模拟召回失败")
        chunk = make_chunk()
        yield QueryUnderstood(
            question=question,
            retrieval_query=question,
            applied_rewrite=False,
            applied_hyde=False,
            elapsed_ms=1.0,
        )
        yield RecallCompleted(
            source=RecallSource.DENSE,
            chunks=(chunk,),
            elapsed_ms=2.0,
        )
        yield FusionCompleted(method="single", chunks=(chunk,), elapsed_ms=0.5)
        yield RerankCompleted(
            chunks=(chunk,),
            candidates=0,
            applied=False,
            elapsed_ms=0.0,
        )
        yield ContextsBuilt(chunks=(chunk,), elapsed_ms=0.1)
        yield GraphAugmented(paths=(), elapsed_ms=0.1)
        yield RetrievalCompleted(
            state=RAGState(
                trace_id=trace_id or "trace-1",
                question=question,
                retrieval_query=question,
                recall_results={RecallSource.DENSE: (chunk,)},
                ranked_chunk_ids=("c1",),
                contexts=(chunk,),
            )
        )
        if not generate:
            return
        yield AnswerTextDelta("先拆后盖 [1]。")
        yield AnswerFinished(
            Answer(
                text="先拆后盖 [1]。",
                citations=(
                    Citation(
                        index=1,
                        chunk_id="c1",
                        file_name="manual.pdf",
                        page_no=3,
                        snippet="内存安装步骤",
                    ),
                ),
                trace_id=trace_id or "trace-1",
            )
        )


class FakeContainer:
    """组合根替身。"""

    def __init__(self, settings: Settings, *, fail: bool = False) -> None:
        self.settings = settings
        self.pipeline = FakeTracePipeline(fail=fail)
        self.closed = False

    def build_rag_pipeline(self, ablation=None, *, budget=None, agentic=None):
        return self.pipeline

    def close(self) -> None:
        self.closed = True


def make_client(*, fail: bool = False) -> Iterator[TestClient]:
    """创建注入替身容器的测试客户端。"""
    settings = get_settings()
    app = create_app(settings, container=FakeContainer(settings, fail=fail))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
def client() -> Iterator[TestClient]:
    """正常流水线客户端。"""
    yield from make_client()


def parse_frames(text: str) -> list[dict]:
    """把 SSE 响应体解析成帧列表，忽略终止帧。"""
    frames: list[dict] = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line.removeprefix("data: ")
        if payload == "[DONE]":
            continue
        frames.append(json.loads(payload))
    return frames


def test_stream_emits_stage_frames_in_order(client: TestClient) -> None:
    """阶段帧必须按链路顺序到达，画布才能逐步点亮。"""
    response = client.post(
        "/api/v1/retrieve/stream",
        json={"query": "如何安装内存？", "generate": False},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = parse_frames(response.text)
    assert [frame["type"] for frame in frames] == [
        "start",
        "stage",
        "stage",
        "stage",
        "stage",
        "stage",
        "stage",
        "done",
    ]
    assert [frame["stage"] for frame in frames if frame["type"] == "stage"] == [
        "query",
        "recall",
        "fusion",
        "rerank",
        "context",
        "graph",
    ]


def test_debug_budget_matches_script_and_preserves_uniform_mode(
    client: TestClient,
) -> None:
    """同一指纹可对应不同深度，开始帧应说明各阶段的真实上限。"""
    settings = get_settings()
    # 单独关精排，检验评测模式没有借用生成链路更大的上下文上限。
    body = {
        "query": "如何安装内存？",
        "top_k": 7,
        "ablation": {"enable_rerank": False},
    }
    url = "/api/v1/retrieve"
    uniform = parse_frames(
        client.post(url + "/stream", json={**body, "generate": False}).text
    )[0]
    request = {**body, "budget_mode": "evaluation"}
    start = parse_frames(
        client.post(url + "/stream", json={**request, "generate": False}).text
    )[0]
    assert uniform["config_fingerprint"] == start["config_fingerprint"]
    original = uniform["retrieval_budget"]
    assert (
        original["dense_top_k"]
        == original["sparse_top_k"]
        == original["graph_top_k"]
        == 7
    )
    assert original["context_top_k"] == settings.generation_context_top_k
    assert start["retrieval_budget"] == {
        "dense_top_k": 7,
        "sparse_top_k": settings.sparse_top_k,
        "graph_top_k": settings.graph_top_k,
        "fusion_top_k": settings.fusion_top_k,
        "rerank_candidate_top_k": settings.rerank_candidate_top_k,
        "rerank_output_top_k": max(settings.rerank_output_top_k, 7),
        "context_top_k": settings.rerank_top_k,
    }


def test_stream_stage_payload_carries_chunks(client: TestClient) -> None:
    """召回帧必须带完整 chunk 结构，调试页面板直接渲染它。"""
    response = client.post(
        "/api/v1/retrieve/stream",
        json={"query": "如何安装内存？", "generate": False},
    )

    frames = parse_frames(response.text)
    recall = next(
        frame
        for frame in frames
        if frame["type"] == "stage" and frame["stage"] == "recall"
    )
    assert recall["payload"]["source"] == "dense"
    assert recall["payload"]["chunks"][0]["chunk_id"] == "c1"
    assert recall["payload"]["chunks"][0]["file_name"] == "manual.pdf"
    assert recall["elapsed_ms"] == 2.0


def test_stream_skips_generation_when_disabled(client: TestClient) -> None:
    """`generate=false` 时不应出现任何答案帧，零 LLM 成本。"""
    response = client.post(
        "/api/v1/retrieve/stream",
        json={"query": "如何安装内存？", "generate": False},
    )

    types = {frame["type"] for frame in parse_frames(response.text)}
    assert "answer-delta" not in types
    assert "answer" not in types


def test_stream_emits_answer_frames_when_enabled(client: TestClient) -> None:
    """`generate=true` 时在检索完成后推送答案增量与最终答案。"""
    response = client.post(
        "/api/v1/retrieve/stream",
        json={"query": "如何安装内存？"},
    )

    frames = parse_frames(response.text)
    assert [frame["type"] for frame in frames[-2:]] == ["answer-delta", "answer"]
    assert frames[-2]["text"] == "先拆后盖 [1]。"
    assert frames[-1]["citations"][0]["chunk_id"] == "c1"


def test_stream_reports_error_frame_when_pipeline_fails() -> None:
    """流已经开始后不能再改状态码，只能把错误作为一帧推给前端。"""
    for test_client in make_client(fail=True):
        response = test_client.post(
            "/api/v1/retrieve/stream",
            json={"query": "如何安装内存？"},
        )

        assert response.status_code == 200
        frames = parse_frames(response.text)
        assert frames[-1]["type"] == "error"
        assert "模拟召回失败" in frames[-1]["message"]
