"""文档管理服务：上传、异步索引、列表、删除。

职责：把「HTTP 上传」与「索引流水线」之间的胶水收拢在一处：落盘、
去重判断、后台任务、状态查询。

在分层中的位置：api/ 的服务层。依赖编排层 `IndexingPipeline`、能力层
抽象 `BaseVectorStore` / `BaseDocumentParser`，不依赖 FastAPI。

设计要点：
- **上传异步索引**：MinerU 解析 + OCR + 图片描述可能需要数分钟，
  同步 HTTP 请求会超时，前端也会一直转圈。接口只负责落盘与入队，
  状态通过文档详情轮询。
- **去重必须在上传时做**：索引流水线本身是「先删后写」，重复上传同一份
  文件会静默重建，用户看不出区别。这里先用与索引完全相同的 doc_id 算法
  判断是否已存在，再决定是否入队。
- **索引任务串行执行**：BGE-M3 与视觉模型都是重资源，并发索引只会互相
  抢内存。单工作线程让上传排队，行为可预测。
- **任务状态是进程内内存**：阶段 4 是单实例演示，重启后队列丢失是可接受的。
  真正的任务持久化属于容器化与多副本阶段，现在引入数据库会让阶段 4
  的交付范围失控。
"""

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from shopkeeper_brain.api.errors import ApiError
from shopkeeper_brain.api.schemas import (
    DeleteDocumentData,
    DocumentItem,
    DocumentListData,
    UploadData,
)
from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.parsing.base import BaseDocumentParser, TextLayerReport
from shopkeeper_brain.pipeline.indexing import IndexingPipeline
from shopkeeper_brain.storage.base import BaseVectorStore, DocumentRecord
from shopkeeper_brain.utils.hashing import evaluation_source_doc_id, file_hash
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 任务状态。与前端展示状态分开：
# - 任务态描述「索引进行到哪一步」；
# - 展示态描述「这份文档现在能不能被检索」。
_STATUS_QUEUED = "queued"
_STATUS_RUNNING = "running"
_STATUS_COMPLETED = "completed"
_STATUS_FAILED = "failed"


@dataclass(frozen=True)
class IndexingJob:
    """一次上传触发的索引任务。"""

    job_id: str
    doc_id: str
    file_names: tuple[str, ...]
    status: str
    message: str = ""
    chunk_count: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class DocumentService:
    """文档管理服务。"""

    def __init__(
        self,
        *,
        settings: Settings,
        parser: BaseDocumentParser,
        indexing_pipeline: IndexingPipeline,
        store: BaseVectorStore,
    ) -> None:
        """初始化。

        Args:
            settings: 全局配置，用于上传目录与大小限制。
            parser: 文档解析器，仅用 `inspect` 计算 doc_id 与判断文字层。
            indexing_pipeline: 索引流水线。
            store: 向量存储，用于去重、列表聚合与删除。
        """
        self._settings = settings
        self._parser = parser
        self._indexing_pipeline = indexing_pipeline
        self._store = store
        self._jobs: dict[str, IndexingJob] = {}
        self._doc_jobs: dict[str, str] = {}
        self._lock = threading.Lock()
        # 单线程：索引是重模型操作，并发没有收益，只会抢内存。
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="shopkeeper-indexer",
        )

    def upload(self, file_name: str, content: bytes) -> UploadData:
        """接收上传文件并加入索引队列。

        Args:
            file_name: 客户端提供的文件名。
            content: 文件字节。

        Returns:
            上传结果，含 doc_id 与 job_id。

        Raises:
            ApiError: 文件为空、超限、不是 PDF、或内容已存在。
        """
        if not content:
            raise ApiError("EMPTY_FILE", "上传文件为空", 400)
        max_bytes = self._settings.max_upload_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise ApiError(
                "FILE_TOO_LARGE",
                f"文件超过 {self._settings.max_upload_mb} MB 上限",
                413,
            )
        if not content.lstrip().startswith(b"%PDF"):
            raise ApiError("INVALID_FILE_TYPE", "仅支持上传 PDF 文件", 400)

        safe_name = _sanitize_file_name(file_name)
        digest = file_hash(content)
        directory = self._settings.upload_dir / digest
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / safe_name
        path.write_bytes(content)

        report = self._inspect(path)
        doc_id = evaluation_source_doc_id(content, report.page_texts)

        existing_chunks = self._store.count_document_chunks(doc_id)
        if existing_chunks > 0:
            raise ApiError(
                "DUPLICATE_DOCUMENT",
                f"该文档已存在（doc_id={doc_id}，{existing_chunks} 个切片）。"
                "如需重新索引，请先删除原文档。",
                409,
            )

        with self._lock:
            active_job_id = self._doc_jobs.get(doc_id)
            active_job = self._jobs.get(active_job_id) if active_job_id else None
            if active_job is not None and active_job.status in (
                _STATUS_QUEUED,
                _STATUS_RUNNING,
                _STATUS_COMPLETED,
            ):
                raise ApiError(
                    "DUPLICATE_DOCUMENT",
                    f"该文档已在索引队列中（job_id={active_job.job_id}，"
                    f"状态={active_job.status}）",
                    409,
                )

            job_id = uuid.uuid4().hex[:12]
            job = IndexingJob(
                job_id=job_id,
                doc_id=doc_id,
                file_names=(safe_name,),
                status=_STATUS_QUEUED,
                message="已加入索引队列",
            )
            self._jobs[job_id] = job
            self._doc_jobs[doc_id] = job_id

        self._executor.submit(self._run_job, job_id, path, doc_id)
        logger.info(
            "文档上传成功，已入队",
            doc_id=doc_id,
            job_id=job_id,
            file_name=safe_name,
            size_bytes=len(content),
        )
        return UploadData(
            doc_id=doc_id,
            job_id=job_id,
            file_names=[safe_name],
            status=_STATUS_QUEUED,
            message="已加入索引队列",
        )

    def list_documents(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        keyword: str = "",
    ) -> DocumentListData:
        """分页列出文档。

        Args:
            page: 页码，从 1 开始。
            page_size: 每页数量。
            keyword: 在文件名、型号、doc_id 中做包含匹配。

        Returns:
            分页结果。
        """
        records = self._store.list_documents()
        items = self._merge_jobs(records)

        needle = keyword.strip().lower()
        if needle:
            items = [
                item
                for item in items
                if needle in item.doc_id.lower()
                or any(needle in name.lower() for name in item.file_names)
                or any(needle in model.lower() for model in item.product_models)
            ]

        items.sort(key=lambda item: item.file_names[0] if item.file_names else "")
        total = len(items)
        start = max(0, (page - 1) * page_size)
        return DocumentListData(
            items=items[start : start + page_size],
            total=total,
            page=page,
            page_size=page_size,
        )

    def get_document(self, doc_id: str) -> DocumentItem:
        """查询单份文档。

        Args:
            doc_id: 文档 ID。

        Returns:
            文档摘要。

        Raises:
            ApiError: 文档不存在。
        """
        with self._lock:
            job_id = self._doc_jobs.get(doc_id)
            job = self._jobs.get(job_id) if job_id else None
        if job is not None and job.status != _STATUS_COMPLETED:
            return _job_to_item(job)

        items = self._merge_jobs(self._store.list_documents())
        for item in items:
            if item.doc_id == doc_id:
                return item
        raise ApiError("DOCUMENT_NOT_FOUND", f"文档不存在：{doc_id}", 404)

    def resolve_source_path(self, doc_id: str) -> tuple[Path, str]:
        """定位文档的原始 PDF，用于在线阅读。

        为什么按文件名反查而不是记录路径：向量库只存切片与元数据，没有
        「原始文件在哪」这一列；doc_id 由内容与文本层算出，与上传时的目录名
        （文件哈希）无关。文件名取自向量库的文档记录，相当于白名单，因此
        不会把任意路径暴露给调用方。

        查找顺序是先上传目录、再语料目录：上传的文件是使用者明确要求入库的，
        语料目录里的同名文件可能是旧版本。

        Args:
            doc_id: 文档 ID。

        Returns:
            （文件路径, 文件名）。

        Raises:
            ApiError: 文档不存在，或原始文件已被移动或删除。
        """
        item = self.get_document(doc_id)
        names = {name for name in item.file_names if name}
        if not names:
            raise ApiError("SOURCE_NOT_FOUND", "该文档没有记录原始文件名", 404)

        for root in (self._settings.upload_dir, self._settings.raw_docs_dir):
            if not root.exists():
                continue
            for path in sorted(root.rglob("*.pdf")):
                if path.name in names:
                    return path, path.name

        raise ApiError(
            "SOURCE_NOT_FOUND",
            "未找到原始 PDF 文件，可能已被移动或删除",
            404,
        )

    def delete_document(self, doc_id: str) -> DeleteDocumentData:
        """物理删除文档及其全部切片。

        Args:
            doc_id: 文档 ID。

        Returns:
            删除结果。

        Raises:
            ApiError: 文档不存在或正在索引。
        """
        with self._lock:
            job_id = self._doc_jobs.get(doc_id)
            job = self._jobs.get(job_id) if job_id else None
            if job is not None and job.status in (_STATUS_QUEUED, _STATUS_RUNNING):
                raise ApiError(
                    "DOCUMENT_INDEXING",
                    "文档正在索引，请等待完成后再删除",
                    409,
                )

        deleted = self._store.count_document_chunks(doc_id)
        if deleted == 0 and job is None:
            raise ApiError("DOCUMENT_NOT_FOUND", f"文档不存在：{doc_id}", 404)

        self._store.delete_by_document(doc_id)
        with self._lock:
            job_ids = [
                key for key, value in self._jobs.items() if value.doc_id == doc_id
            ]
            for key in job_ids:
                self._jobs.pop(key, None)
            self._doc_jobs.pop(doc_id, None)

        logger.info("文档已删除", doc_id=doc_id, deleted_chunks=deleted)
        return DeleteDocumentData(doc_id=doc_id, deleted_chunks=deleted)

    def close(self) -> None:
        """停止后台索引线程。"""
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _inspect(self, path: Path) -> TextLayerReport:
        """探测 PDF 并返回文字层报告。

        探测失败说明文件虽然以 %PDF 开头但结构损坏，应该在入队前就告诉
        用户，而不是让后台任务失败后才发现。
        """
        try:
            return self._parser.inspect(path)
        except (ShopkeeperBrainError, OSError) as error:
            raise ApiError(
                "INVALID_PDF",
                f"无法解析该 PDF：{error}",
                422,
            ) from error

    def _run_job(self, job_id: str, path: Path, doc_id: str) -> None:
        """后台执行索引。"""
        self._update_job(job_id, status=_STATUS_RUNNING, message="正在解析与索引")
        try:
            report = self._indexing_pipeline.index_path(path)
        except Exception as error:
            logger.exception("文档索引任务失败", job_id=job_id, doc_id=doc_id)
            self._update_job(
                job_id,
                status=_STATUS_FAILED,
                message=f"索引失败：{error}",
            )
            return

        summary = next(
            (item for item in report.documents if item.doc_id == doc_id),
            None,
        )
        if summary is None:
            reason = "解析后没有有效文本"
            if report.failed:
                reason = report.failed[0][1]
            elif report.skipped:
                reason = report.skipped[0][1]
            self._update_job(job_id, status=_STATUS_FAILED, message=reason)
            return

        self._update_job(
            job_id,
            status=_STATUS_COMPLETED,
            message="索引完成",
            chunk_count=summary.chunk_count,
            file_names=summary.file_names,
        )
        logger.info(
            "文档索引任务完成",
            job_id=job_id,
            doc_id=doc_id,
            chunks=summary.chunk_count,
        )

    def _update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        message: str | None = None,
        chunk_count: int | None = None,
        file_names: tuple[str, ...] | None = None,
    ) -> None:
        """更新任务状态。"""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            updates: dict[str, object] = {"updated_at": datetime.now(UTC)}
            if status is not None:
                updates["status"] = status
            if message is not None:
                updates["message"] = message
            if chunk_count is not None:
                updates["chunk_count"] = chunk_count
            if file_names is not None:
                updates["file_names"] = file_names
            self._jobs[job_id] = replace(job, **updates)

    def _merge_jobs(self, records: list[DocumentRecord]) -> list[DocumentItem]:
        """把向量库里的文档与内存中的任务合并成统一列表。

        刚上传、还在索引中的文档不在向量库里，但用户需要看到它。
        已完成的文档以向量库为准 —— 它才是「能不能被检索到」的事实来源。
        """
        with self._lock:
            jobs = list(self._jobs.values())
        jobs_by_doc = {job.doc_id: job for job in jobs}

        items: list[DocumentItem] = []
        known: set[str] = set()
        for record in records:
            known.add(record.doc_id)
            job = jobs_by_doc.get(record.doc_id)
            status = "active" if record.is_active else "inactive"
            job_id = None
            message = ""
            if job is not None and job.status != _STATUS_COMPLETED:
                status = _job_display_status(job.status)
                job_id = job.job_id
                message = job.message
            items.append(
                DocumentItem(
                    doc_id=record.doc_id,
                    file_names=list(record.file_names),
                    product_models=list(record.product_models),
                    brand=record.brand,
                    doc_type=record.doc_type,
                    status=status,
                    chunk_count=record.chunk_count,
                    job_id=job_id,
                    message=message,
                )
            )

        for job in jobs:
            if job.doc_id in known:
                continue
            items.append(_job_to_item(job))
        return items


def _job_display_status(job_status: str) -> str:
    """任务状态转换成前端展示状态。"""
    if job_status == _STATUS_RUNNING:
        return "indexing"
    return job_status


def _job_to_item(job: IndexingJob) -> DocumentItem:
    """任务转换成文档列表项。"""
    return DocumentItem(
        doc_id=job.doc_id,
        file_names=list(job.file_names),
        status=_job_display_status(job.status),
        chunk_count=job.chunk_count,
        job_id=job.job_id,
        message=job.message,
    )


def _sanitize_file_name(file_name: str) -> str:
    """清洗客户端文件名。

    只保留文件名部分并剔除路径分隔符与控制字符。保留中文：语料文件名
    大量使用中文，转成拼音或哈希会让人无法在列表里认出文档。
    """
    base = Path(file_name.replace("\\", "/")).name
    safe = "".join(
        char for char in base if char.isprintable() and char not in "/\\"
    ).strip()
    if not safe:
        safe = "upload.pdf"
    if len(safe) > 120:
        safe = safe[-120:]
    if not safe.lower().endswith(".pdf"):
        safe += ".pdf"
    return safe
