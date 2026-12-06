"""文档领域模型。

职责：定义文档在「解析产物」与「持久化元数据」两个阶段的形态。

在分层中的位置：领域层 core/，被 parsing / storage / pipeline 共同引用。

设计要点：
- 为什么区分 `ParsedDocument` 与 `DocumentMetadata`：
  解析器只该关心「我抽出了什么文字」，不该关心租户、权限、版本这些业务字段；
  反之，存储层不该关心解析器内部怎么分页。两者的生命周期也不同 ——
  ParsedDocument 是中间产物，DocumentMetadata 是长期资产。
- `file_hash` 与 `content_hash` 必须分开：
  file_hash 是 PDF 字节哈希，用于判断「这是不是同一个文件」；
  content_hash 是解析后文本哈希，用于判断「内容有没有变」。
  扫描件提取出的文本是空字符串，5 份不同扫描件的 content_hash 完全相同，
  若用 content_hash 做去重会把它们误判成同一份文档 —— 因此去重必须用 file_hash。
"""

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import datetime

from shopkeeper_brain.core.enums import (
    DocumentStatus,
    ParseMethod,
    ParseStatus,
    Visibility,
)


@dataclass(frozen=True)
class ParsedPage:
    """单页解析结果。

    Args:
        page_no: 物理页码，从 1 开始。之所以用物理页码而非印刷页码，
            是因为引用回溯时用户按阅读器页码翻页，物理页码才可定位；
            扫描件同一页可能印有两个页码，印刷页码不可靠。
        text: 该页提取出的纯文本，可能为空（纯图片页）。
    """

    page_no: int
    text: str


@dataclass(frozen=True)
class ParsedImage:
    """解析阶段从 PDF 中抽出的图片。

    图片本身不进入向量库，也不单独成 chunk；它由后续编排层交给视觉模型
    生成标题与描述、上传对象存储，再把地址写回 Markdown，随正文切片一起
    被检索和展示。

    Args:
        image_id: 文档内稳定的图片 ID，格式 `p{page_no:03d}_i{block_index:03d}`。
            用页码 + 版面块序号而非随机 ID，保证同一 PDF 重复解析得到相同键，
            图片描述缓存才能命中。
        page_no: 物理页码，从 1 开始。
        markdown_ref: MinerU Markdown 中的原始相对路径（如
            `images/page_3_image_9.jpg`），用于在 Markdown 中定位并替换。
        file_path: 解析后落盘的绝对路径。缓存命中时直接指向该文件。
        bbox: 版面坐标 `(x0, y0, x1, y1)`，归一化到 0~1。保留它是为了
            后续做图片裁剪、前端高亮或按区域重排时不必重新解析 PDF。
        width: 图片像素宽，0 表示未知。
        height: 图片像素高，0 表示未知。
    """

    image_id: str
    page_no: int
    markdown_ref: str
    file_path: str
    bbox: tuple[float, float, float, float] = ()
    width: int = 0
    height: int = 0


@dataclass(frozen=True)
class ParsedDocument:
    """一份文档的解析产物，尚未分配 doc_id。

    字段与解析器能力一一对应，不含任何业务字段（租户、权限等），
    保持解析层职责单一。

    Args:
        file_name: 原始文件名（含扩展名），引用展示时使用。
        file_hash: PDF 字节哈希，去重依据。
        pages: 逐页解析结果，保留页级结构以便切片时写入 page_no。
        markdown: 拼接后的全文 Markdown。保留它是因为标题层级切分器需要
            完整的标题结构，按页切碎会丢失跨页标题的上下文。
        page_offsets: 每页在 `markdown` 中的起始字符偏移，长度等于页数。
            切分器只能拿到偏移（chunk 在 markdown 中的位置），而引用需要
            「这一块在第几页」。记录页起点后，用二分查找即可把偏移映射成页码，
            不必在切片文本里插入会污染检索内容的页分隔符。
        parse_method: 实际使用的解析方式。
        parse_status: 解析质量状态。
        char_count: 全文有效字符数，用于快速判断是否解析失败（接近 0 即异常）。
        images: 从 PDF 中抽出的图片。默认空元组，让不产出图片的解析器
            （PyMuPDF / RapidOCR）无需改动。
    """

    file_name: str
    file_hash: str
    pages: tuple[ParsedPage, ...]
    markdown: str
    parse_method: ParseMethod
    page_offsets: tuple[int, ...] = ()
    parse_status: ParseStatus = ParseStatus.SUCCESS
    char_count: int = 0
    images: tuple[ParsedImage, ...] = ()

    @property
    def page_count(self) -> int:
        """页数。"""
        return len(self.pages)

    @property
    def is_empty(self) -> bool:
        """是否没有提取到任何文字。

        扫描件常见这种情况。调用方据此决定是否触发 OCR，
        而不是让空文本静默流入切片环节产生无意义 chunk。
        """
        return self.char_count == 0

    def page_no_at(self, offset: int) -> int:
        """把 Markdown 字符偏移映射为物理页码（从 1 开始）。

        偏移可能落在两页之间：若某页为空，其起始偏移与下一页相同，
        二分查找会得到后一页。这是期望行为 —— 没有文字的空页不可能
        成为引用来源。

        Args:
            offset: 相对 `markdown` 起点的字符偏移。

        Returns:
            页码。偏移越界时钳制到第一页或最后一页，避免切片尾部换行
            导致的越界抛错。
        """
        if not self.page_offsets:
            return 1
        safe_offset = max(0, min(offset, self.page_offsets[-1]))
        index = bisect_right(self.page_offsets, safe_offset) - 1
        return index + 1


@dataclass(frozen=True)
class DocumentMetadata:
    """文档的持久化元数据。

    字段分组见 PLAN §3.6.2。标注「预留」的字段在阶段 1 写入默认值，
    不参与业务逻辑，但必须建进 Milvus schema —— Milvus 加字段需要重建
    collection 并重灌全部数据，代价远高于提前留空。

    Args:
        doc_id: 文档唯一标识。
        file_hash: PDF 字节哈希，去重依据。
        content_hash: 解析后文本哈希，增量更新检测依据。
        file_names: 该内容对应的全部文件名。同一份手册常被拆成多个型号名发布
            （如 G540 / S520 Gen2 / S540 内容完全相同），合并后必须保留全部
            文件名，否则「G540 怎么加内存」这类问题会检索不到。
        product_models: 该文档适用的全部型号，同样必须保留全部而非只留一个。
        page_count: 页数。
        char_count: 有效字符数。
    """

    # ── 身份 ──
    doc_id: str
    file_hash: str
    content_hash: str

    # ── 溯源 ──
    file_names: tuple[str, ...]
    file_size: int = 0
    mime_type: str = "application/pdf"
    source_uri: str | None = None

    # ── 业务 ──
    brand: str = ""
    product_line: str = ""
    product_models: tuple[str, ...] = ()
    category: str = ""
    doc_type: str = "user_manual"
    language: str = "zh-cn"
    region: str | None = None

    # ── 版本 ──
    doc_version: str = ""
    effective_date: datetime | None = None
    supersedes: str | None = None

    # ── 权限（预留，阶段 1 恒为默认值） ──
    tenant_id: str = "default"
    visibility: Visibility = Visibility.INTERNAL
    allowed_roles: tuple[str, ...] = ()

    # ── 生命周期 ──
    status: DocumentStatus = DocumentStatus.ACTIVE
    created_at: datetime | None = None
    updated_at: datetime | None = None
    ingested_at: datetime | None = None
    deleted_at: datetime | None = None

    # ── 质检 ──
    parse_status: ParseStatus = ParseStatus.SUCCESS
    parse_method: ParseMethod = ParseMethod.PYMUPDF
    page_count: int = 0
    char_count: int = 0
    quality_score: float | None = None

    # ── 扩展 ──
    # 未预期字段的兜底容器。宁可把不确定的字段塞进这里，也不要等上线后改 schema。
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def primary_file_name(self) -> str:
        """用于引用的主文件名。

        合并后的文档有多个文件名，取排序后的第一个作为展示名，
        保证同一文档每次展示的名称稳定（不依赖导入顺序）。
        """
        return sorted(self.file_names)[0] if self.file_names else ""

    @property
    def is_active(self) -> bool:
        """是否处于可用状态。软删除过滤统一走这里，避免各调用点判断不一致。"""
        return self.status is DocumentStatus.ACTIVE and self.deleted_at is None
