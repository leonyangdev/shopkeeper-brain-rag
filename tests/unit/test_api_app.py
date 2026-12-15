"""API 路由的契约测试。

用替身容器替代真实模型与 Milvus，验证「协议、响应壳、错误壳」三件事：
这些是前端直接依赖的契约，不能等到联调时才发现字段名对不上。
"""

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shopkeeper_brain.api.app import create_app
from shopkeeper_brain.api.errors import ApiError
from shopkeeper_brain.api.schemas import (
    DeleteDocumentData,
    DocumentItem,
    DocumentListData,
    UploadData,
)
from shopkeeper_brain.config.settings import Settings, get_settings
from shopkeeper_brain.core.answer import Answer, Citation
from shopkeeper_brain.core.chunk import ChunkMetadata
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.generation.generator import AnswerFinished, AnswerTextDelta
from shopkeeper_brain.pipeline.rag import RAGState, RetrievalCompleted
from shopkeeper_brain.storage.base import DocumentRecord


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


class FakeVectorStore:
    """只实现健康检查用到的存储方法。"""

    def count_chunks(self, expr: str | None = None) -> int:
        return 42

    def list_documents(self) -> list[DocumentRecord]:
        return [
            DocumentRecord(
                doc_id="doc-1",
                file_names=("manual.pdf",),
                product_models=("W515X",),
                brand="华为",
                chunk_count=42,
            )
        ]

    def count_document_chunks(self, doc_id: str) -> int:
        return 42


class FakeDocumentService:
    """文档服务替身：固定返回一份文档，重复上传抛 409。"""

    def __init__(self) -> None:
        self._source_dir = Path(tempfile.mkdtemp())
        (self._source_dir / "manual.pdf").write_bytes(b"%PDF-1.4 fake")

    def upload(self, file_name: str, content: bytes):
        if file_name == "new.pdf":
            return UploadData(
                doc_id="doc-2",
                job_id="job-1",
                file_names=[file_name],
                status="queued",
                message="已加入索引队列",
            )
        raise ApiError("DUPLICATE_DOCUMENT", "该文档已存在，请勿重复上传", 409)

    def list_documents(
        self,
        *,
        page: int,
        page_size: int,
        keyword: str,
    ) -> DocumentListData:
        return DocumentListData(
            items=[self._item()],
            total=1,
            page=page,
            page_size=page_size,
        )

    def get_document(self, doc_id: str) -> DocumentItem:
        if doc_id != "doc-1":
            raise ApiError("DOCUMENT_NOT_FOUND", f"文档不存在：{doc_id}", 404)
        return self._item()

    def delete_document(self, doc_id: str) -> DeleteDocumentData:
        return DeleteDocumentData(doc_id=doc_id, deleted_chunks=42)

    def resolve_source_path(self, doc_id: str) -> tuple[Path, str]:
        if doc_id != "doc-1":
            raise ApiError("DOCUMENT_NOT_FOUND", f"文档不存在：{doc_id}", 404)
        return self._source_dir / "manual.pdf", "manual.pdf"

    @staticmethod
    def _item() -> DocumentItem:
        return DocumentItem(
            doc_id="doc-1",
            file_names=["manual.pdf"],
            product_models=["W515X"],
            brand="华为",
            status="active",
            chunk_count=42,
        )


class FakePipeline:
    """问答流水线替身：返回固定检索状态与一段流式答案。"""

    def retrieve(self, query: str, *, trace_id: str = "") -> RAGState:
        chunk = make_chunk()
        return RAGState(
            trace_id=trace_id or "trace-1",
            question=query,
            retrieval_query=query,
            recall_results={RecallSource.DENSE: (chunk,)},
            ranked_chunk_ids=("c1",),
            contexts=(chunk,),
        )

    def stream_answer(
        self,
        question: str,
        *,
        trace_id: str = "",
        thread_id: str = "",
    ) -> Iterator[object]:
        state = self.retrieve(question, trace_id=trace_id)
        yield RetrievalCompleted(state=state)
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
                trace_id=state.trace_id,
            )
        )


class FakeConversationStore:
    """对话记录替身：健康检查只用到 ping。"""

    def ping(self) -> bool:
        return True


class FakeContainer:
    """组合根替身。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.vector_store = FakeVectorStore()
        self.document_service = FakeDocumentService()
        self.conversation_store = FakeConversationStore()
        self.pipeline = FakePipeline()
        self.closed = False

    def build_rag_pipeline(self, ablation=None, *, budget=None, agentic=None):
        return self.pipeline

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def client() -> Iterator[TestClient]:
    """创建注入替身容器的测试客户端。"""
    settings = get_settings()
    app = create_app(settings, container=FakeContainer(settings))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_health_reports_components_and_ablation(client: TestClient) -> None:
    """健康检查必须给出组件状态与开关快照。"""
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert "milvus" in body["components"]
    assert body["components"]["milvus"]["status"] == "ok"
    assert "enable_rerank" in body["ablation"]
    assert body["trace_id"] == response.headers["x-trace-id"]


def test_list_documents_uses_unified_envelope(client: TestClient) -> None:
    """成功响应统一为 code/message/data/trace_id。"""
    response = client.get("/api/v1/documents")

    assert response.status_code == 200
    body = response.json()
    assert body["code"] == "OK"
    assert body["data"]["total"] == 1
    assert body["data"]["items"][0]["file_names"] == ["manual.pdf"]
    assert body["trace_id"] == response.headers["x-trace-id"]


def test_upload_duplicate_returns_409_with_unified_error(
    client: TestClient,
) -> None:
    """重复上传必须明确报错，不能静默成功。"""
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("manual.pdf", b"%PDF-1.7\n", "application/pdf")},
    )

    assert response.status_code == 409
    body = response.json()
    assert body["code"] == "DUPLICATE_DOCUMENT"
    assert "已存在" in body["message"]
    assert body["trace_id"] == response.headers["x-trace-id"]


def test_upload_success_returns_job_and_doc_id(client: TestClient) -> None:
    """上传成功返回 doc_id 与 job_id，前端据此轮询状态。"""
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("new.pdf", b"%PDF-1.7\n", "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["doc_id"] == "doc-2"
    assert data["job_id"] == "job-1"
    assert data["status"] == "queued"


def test_delete_document_returns_deleted_chunks(client: TestClient) -> None:
    """删除接口返回删除的切片数，便于前端提示。"""
    response = client.delete("/api/v1/documents/doc-1")

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["doc_id"] == "doc-1"
    assert data["deleted_chunks"] == 42


def test_document_not_found_returns_404(client: TestClient) -> None:
    """不存在的文档返回统一 404。"""
    response = client.get("/api/v1/documents/unknown")

    assert response.status_code == 404
    assert response.json()["code"] == "DOCUMENT_NOT_FOUND"


def test_chat_rejects_empty_question(client: TestClient) -> None:
    """空问题在流开始前就应返回 400，而不是建立一条空 SSE。"""
    response = client.post("/api/v1/chat", json={"messages": []})

    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "EMPTY_QUESTION"
    assert body["trace_id"]


def test_chat_streams_ui_message_protocol(client: TestClient) -> None:
    """聊天接口必须输出 AI SDK 可消费的帧序列。"""
    payload = {
        "id": "chat-1",
        "trigger": "submit-message",
        "messages": [
            {
                "id": "m1",
                "role": "user",
                "parts": [{"type": "text", "text": "怎么装内存？"}],
            }
        ],
    }

    with client.stream("POST", "/api/v1/chat", json=payload) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["x-vercel-ai-ui-message-stream"] == "v1"
        raw_frames = [
            line[len("data: ") :]
            for line in response.iter_lines()
            if line.startswith("data: ")
        ]

    assert raw_frames[-1] == "[DONE]"
    frames = [json.loads(frame) for frame in raw_frames[:-1]]
    types = [frame["type"] for frame in frames]

    assert types[0] == "start"
    assert "reasoning-start" in types
    assert "data-retrieval-trace" in types
    assert "text-delta" in types
    assert "data-citations" in types
    assert types[-1] == "finish"

    text = "".join(frame["delta"] for frame in frames if frame["type"] == "text-delta")
    assert text == "先拆后盖 [1]。"
    citations = next(
        frame["data"]["citations"]
        for frame in frames
        if frame["type"] == "data-citations"
    )
    assert citations[0]["file_name"] == "manual.pdf"
    assert citations[0]["page_no"] == 3


def test_debug_questions_expose_only_the_prompt_and_filter_labels(
    tmp_path: Path,
) -> None:
    """读配置指定的题库，保留文件顺序，不能把黄金答案或证据泄露给调试页。"""
    path = tmp_path / "questions.jsonl"
    options = [
        {
            "id": "q002",
            "dimension": "multi_hop",
            "split": "dev",
            "question": "如何保存和导出？",
        },
        {
            "id": "q001",
            "dimension": "out_of_scope",
            "split": "test",
            "question": "有其他规格吗？",
        },
    ]
    private = {
        "reference_answer": "仅允许评分时使用",
        "expected_doc_ids": ["doc"],
        "expected_chunk_ids": ["chunk"],
        "expected_facts": ["fact"],
    }
    path.write_text(
        "\n".join(json.dumps({**row, **private}) for row in options), encoding="utf-8"
    )
    settings = Settings(_env_file=None, eval_set_path=path)
    with TestClient(create_app(settings, container=FakeContainer(settings))) as client:
        response = client.get("/api/v1/retrieve/questions")
    assert response.status_code == 200
    assert response.json()["data"] == options


def test_unavailable_question_bank_does_not_block_manual_input(tmp_path: Path) -> None:
    """题库是辅助输入。文件缺失、格式错误都不能阻断独立的手写检索。"""
    path = tmp_path / "missing.jsonl"
    settings = Settings(_env_file=None, eval_set_path=path)
    with TestClient(create_app(settings, container=FakeContainer(settings))) as client:
        url = "/api/v1/retrieve/questions"
        assert client.get(url).status_code == 404
        path.write_text("bad json", encoding="utf-8")
        response = client.get(url)
        assert response.status_code == 503
        assert response.json()["code"] == "QUESTIONS_UNAVAILABLE"
        assert str(path) not in response.text
        assert (
            client.post("/api/v1/retrieve", json={"query": "手工问题"}).status_code
            == 200
        )


def test_retrieve_reports_evaluation_budget(client: TestClient) -> None:
    """普通 JSON 请求也能复现脚本预算，非法模式不能静默回退到统一深度。"""
    url = "/api/v1/retrieve"
    body = {"query": "如何安装内存？", "top_k": 3}
    settings = get_settings()
    response = client.post(url, json={**body, "budget_mode": "evaluation"})
    assert response.status_code == 200
    budget = response.json()["data"]["retrieval_budget"]
    assert budget["dense_top_k"] == 3
    assert budget["sparse_top_k"] == settings.sparse_top_k
    assert budget["graph_top_k"] == settings.graph_top_k
    assert client.post(url, json={**body, "budget_mode": "typo"}).status_code == 422


def test_retrieve_returns_recall_and_contexts(client: TestClient) -> None:
    """检索调试接口必须保留分路结果与最终上下文。"""
    response = client.post(
        "/api/v1/retrieve",
        json={"query": "怎么装内存？", "top_k": 5},
    )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["recall"]["dense"][0]["chunk_id"] == "c1"
    assert data["contexts"][0]["file_name"] == "manual.pdf"
    assert data["context_count"] == 1
    assert data["elapsed_ms"] >= 0


@pytest.mark.parametrize(
    "field",
    ["enable_product_scope", "enable_contextual_reranking", "enable_graph_coverage"],
)
def test_retrieve_overrides_one_ranking_switch(client: TestClient, field: str) -> None:
    """未传开关应继承服务端值，显式覆盖只对本次请求生效。"""
    defaults = client.get("/health").json()
    baseline = defaults["ablation"]
    request = {"query": "怎么装内存？"}
    override = {field: not baseline[field]}
    changed = client.post(
        "/api/v1/retrieve", json={**request, "ablation": override}
    ).json()["data"]
    assert changed["ablation"] == {**baseline, **override}
    assert changed["config_fingerprint"] != defaults["config_fingerprint"]
    restored = client.post("/api/v1/retrieve", json=request).json()["data"]
    assert restored["ablation"] == baseline
    assert restored["config_fingerprint"] == defaults["config_fingerprint"]


def test_validation_error_is_unified(client: TestClient) -> None:
    """字段校验失败也必须返回 code/message/trace_id。"""
    response = client.post("/api/v1/retrieve", json={"query": ""})

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "VALIDATION_ERROR"
    assert body["trace_id"]


def test_read_document_file_returns_inline_pdf(client: TestClient) -> None:
    """在线阅读必须返回 PDF 字节并用 inline 渲染，而不是触发下载。"""
    response = client.get("/api/v1/documents/doc-1/file")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline")
    assert response.content.startswith(b"%PDF")


def test_read_document_file_returns_404_for_unknown_document(
    client: TestClient,
) -> None:
    """未知文档必须走统一错误壳，而不是把文件路径暴露给调用方。"""
    response = client.get("/api/v1/documents/unknown/file")

    assert response.status_code == 404
    assert response.json()["code"] == "DOCUMENT_NOT_FOUND"
