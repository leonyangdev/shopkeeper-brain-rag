"""文档管理路由。

职责：上传、分页列表、详情、删除。

在分层中的位置：api/ 路由层。真正的落盘、去重与后台索引在
`api/document_service.py`。

设计要点：
- **上传返回 202 语义**：接口只完成落盘与入队，不等待索引。前端拿
  `doc_id` 轮询详情。这里用默认 200，是为了让前端 `fetch` 少写一个
  「非 2xx 也可能是成功」的分支；真正的状态由响应体 `status` 表达。
- **重复上传返回 409**：用户需要明确知道「这份文件已经在库里」，
  而不是看到一个空成功提示。错误体里带 doc_id 与已有切片数。
"""

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import FileResponse

from shopkeeper_brain.api.deps import ApiContainer, get_container
from shopkeeper_brain.api.errors import ok
from shopkeeper_brain.api.schemas import (
    ApiResponse,
    DeleteDocumentData,
    DocumentDetailData,
    DocumentItem,
    DocumentListData,
    ErrorResponse,
    UploadData,
)

router = APIRouter(prefix="/documents", tags=["文档管理"])

_ERROR_RESPONSES = {
    400: {"model": ErrorResponse, "description": "请求不合法"},
    404: {"model": ErrorResponse, "description": "文档不存在"},
    409: {"model": ErrorResponse, "description": "文档已存在或正在索引"},
    422: {"model": ErrorResponse, "description": "PDF 无法解析"},
    503: {"model": ErrorResponse, "description": "向量库不可用"},
}


@router.post(
    "/upload",
    response_model=ApiResponse[UploadData],
    summary="上传文档",
    description=(
        "上传 PDF 并加入索引队列。接口立即返回 doc_id 与 job_id，"
        "索引在后台串行执行；请轮询 `GET /api/v1/documents/{doc_id}` "
        "查看状态（queued → indexing → active / failed）。"
        "内容重复时返回 409。"
    ),
    responses=_ERROR_RESPONSES,
)
async def upload_document(
    file: UploadFile = File(..., description="PDF 文件"),
    container: ApiContainer = Depends(get_container),
) -> dict:
    """上传并排队索引。"""
    content = await file.read()
    data = container.document_service.upload(
        file.filename or "upload.pdf",
        content,
    )
    return ok(data.model_dump(), message=data.message)


@router.get(
    "",
    response_model=ApiResponse[DocumentListData],
    summary="文档列表",
    description="分页列出已入库文档与正在索引的任务，可按文件名、型号或文档 ID 搜索。",
    responses={503: {"model": ErrorResponse, "description": "向量库不可用"}},
)
def list_documents(
    page: int = Query(default=1, ge=1, description="页码，从 1 开始"),
    page_size: int = Query(default=20, ge=1, le=100, description="每页数量"),
    keyword: str = Query(default="", description="文件名 / 型号 / doc_id 包含匹配"),
    container: ApiContainer = Depends(get_container),
) -> dict:
    """分页列出文档。"""
    data = container.document_service.list_documents(
        page=page,
        page_size=page_size,
        keyword=keyword,
    )
    return ok(data.model_dump())


@router.get(
    "/{doc_id}",
    response_model=ApiResponse[DocumentDetailData],
    summary="文档详情",
    description="查看单个文档的索引状态、切片数与型号信息。前端用它轮询索引进度。",
    responses=_ERROR_RESPONSES,
)
def get_document(
    doc_id: str,
    container: ApiContainer = Depends(get_container),
) -> dict:
    """查询文档详情。"""
    item: DocumentItem = container.document_service.get_document(doc_id)
    return ok(DocumentDetailData(item=item).model_dump())


@router.get(
    "/{doc_id}/file",
    summary="在线阅读原始 PDF",
    description=(
        "返回文档的原始 PDF。`Content-Disposition: inline` 让浏览器直接渲染，"
        "前端用 iframe 嵌入即可在线阅读；原始文件已被移动或删除时返回 404。"
    ),
    responses={404: {"model": ErrorResponse, "description": "文档或原始文件不存在"}},
)
def read_document_file(
    doc_id: str,
    container: ApiContainer = Depends(get_container),
) -> FileResponse:
    """返回原始 PDF 文件。"""
    path, file_name = container.document_service.resolve_source_path(doc_id)
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=file_name,
        content_disposition_type="inline",
    )


@router.delete(
    "/{doc_id}",
    response_model=ApiResponse[DeleteDocumentData],
    summary="删除文档",
    description="物理删除文档及其全部切片，不可恢复。正在索引的文档返回 409。",
    responses=_ERROR_RESPONSES,
)
def delete_document(
    doc_id: str,
    container: ApiContainer = Depends(get_container),
) -> dict:
    """删除文档。"""
    data = container.document_service.delete_document(doc_id)
    return ok(data.model_dump(), message="文档已删除")
