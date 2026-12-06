"""图片增强编排。

职责：把解析阶段抽出的图片交给视觉模型生成标题/描述，压缩后上传 MinIO，
      再把「标题 + 描述 + 公开 URL」写回 Markdown。

在分层中的位置：编排层 pipeline。依赖能力层抽象（`BaseImageDescriber`、
`BaseObjectStore`），不直接依赖 Qwen 或 MinIO 实现。

设计要点：
- **图片不进向量库、不单独成 chunk**：描述文本随图片所在正文一起切分，
  检索命中正文就能看到图片；这样不会让图片描述与上下文割裂，也不会
  为每张图额外制造一个语义孤立的向量。
- **替换后必须修正 `page_offsets`**：图片占位行被替换成更长的标题、URL
  与描述，后续字符整体后移；不修正会让 chunk 的页码全部偏大。这里按
  「替换位置之前的偏移才平移」精确计算，而不是重新扫描 Markdown。
- **描述失败也要上传图片**：视觉模型失败时用通用标题占位，图片仍然可见；
  视觉失败不应让整份文档索引失败。MinIO 失败则保留 MinerU 原始引用并告警，
  同样不中断。
- **描述结果落 sidecar 缓存**：重复执行索引（改切片参数、重建 collection）
  时不必对同一张图重复跑 7B 模型，这是把一次全量索引从数小时压到数分钟的
  关键。缓存键同时校验源图片哈希，图片变化会自动重算。
"""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image as PillowImage

from shopkeeper_brain.core.document import ParsedDocument, ParsedImage
from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.image_processing.base import BaseImageDescriber
from shopkeeper_brain.storage.object_base import BaseObjectStore
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ImageEnrichmentStats:
    """一次图片增强的统计。

    Args:
        total: 文档内图片总数。
        described: 成功生成描述的数量。
        skipped: 因尺寸过小被跳过的数量。
        failed: 描述或上传失败的数量。
    """

    total: int = 0
    described: int = 0
    skipped: int = 0
    failed: int = 0


@dataclass(frozen=True)
class _ImageResult:
    """单张图片的处理结果。"""

    image: ParsedImage
    title: str
    description: str
    url: str
    skipped: bool = False


class ImageEnricher:
    """图片描述 + 上传 + Markdown 回写。"""

    def __init__(
        self,
        describer: BaseImageDescriber,
        object_store: BaseObjectStore,
        *,
        min_width: int = 80,
        min_height: int = 80,
        max_width: int = 1600,
        jpeg_quality: int = 88,
    ) -> None:
        """初始化。

        Args:
            describer: 图片描述器。
            object_store: 图片对象存储。
            min_width: 小于该宽度的图片视为图标/装饰线，跳过描述与上传。
            min_height: 小于该高度的图片视为图标/装饰线。
            max_width: 上传前压缩到的最大宽度。
            jpeg_quality: JPEG 质量。
        """
        self._describer = describer
        self._object_store = object_store
        self._min_width = min_width
        self._min_height = min_height
        self._max_width = max_width
        self._jpeg_quality = jpeg_quality
        self._bucket_ready = False
        # 模型加载失败后不再对后续每张图重复尝试，避免整批索引被拖死。
        self._describer_failed = False

    def enrich(
        self,
        document: ParsedDocument,
        *,
        doc_id: str,
    ) -> tuple[ParsedDocument, ImageEnrichmentStats]:
        """增强文档中的图片引用。

        Args:
            document: 解析产物。
            doc_id: 文档 ID，用于 MinIO 对象键前缀。

        Returns:
            增强后的解析产物与统计。没有图片时原样返回。
        """
        if not document.images:
            return document, ImageEnrichmentStats()

        self._ensure_bucket()
        replacements: list[tuple[int, str, str]] = []
        described = skipped = failed = 0

        for image in document.images:
            placeholder = f"![{image.image_id}]({image.markdown_ref})"
            position = document.markdown.find(placeholder)
            if position < 0:
                logger.warning(
                    "Markdown 中找不到图片占位行",
                    doc_id=doc_id,
                    image_id=image.image_id,
                    ref=image.markdown_ref,
                )
                failed += 1
                continue

            result = self._process_image(image, doc_id=doc_id)
            if result.skipped:
                skipped += 1
                replacements.append((position, placeholder, ""))
                continue
            if result.url:
                replacement = _format_markdown(result)
                replacements.append((position, placeholder, replacement))
                described += 1
            else:
                failed += 1

        if not replacements:
            return document, ImageEnrichmentStats(
                total=len(document.images),
                described=described,
                skipped=skipped,
                failed=failed,
            )

        # 从后往前替换，避免前面的替换让后面的位置失效。
        markdown = document.markdown
        for position, old, new in sorted(replacements, reverse=True):
            markdown = markdown[:position] + new + markdown[position + len(old) :]

        # 页偏移修正：只有替换位置在页起点之前，才会把该页整体后移。
        adjusted_offsets = tuple(
            offset
            + sum(
                len(new) - len(old)
                for position, old, new in replacements
                if position < offset
            )
            for offset in document.page_offsets
        )

        enriched = replace(
            document,
            markdown=markdown,
            page_offsets=adjusted_offsets,
        )
        stats = ImageEnrichmentStats(
            total=len(document.images),
            described=described,
            skipped=skipped,
            failed=failed,
        )
        logger.info(
            "图片增强完成",
            doc_id=doc_id,
            total=stats.total,
            described=stats.described,
            skipped=stats.skipped,
            failed=stats.failed,
        )
        return enriched, stats

    def _ensure_bucket(self) -> None:
        """确保 MinIO 桶存在。失败只告警，由上传阶段逐张记录失败。"""
        if self._bucket_ready:
            return
        try:
            self._object_store.ensure_bucket()
            self._bucket_ready = True
        except ShopkeeperBrainError as error:
            logger.error("MinIO 桶初始化失败，图片将保留原始引用", error=str(error))

    def _process_image(self, image: ParsedImage, *, doc_id: str) -> _ImageResult:
        """处理一张图片：读尺寸、生成描述、压缩、上传。"""
        source = Path(image.file_path)
        if not source.is_file():
            logger.warning("图片文件不存在", image_id=image.image_id, path=str(source))
            return _ImageResult(image, "", "", "", skipped=False)

        try:
            with PillowImage.open(source) as picture:
                width, height = picture.size
        except OSError as error:
            logger.warning("图片无法读取", image_id=image.image_id, error=str(error))
            return _ImageResult(image, "", "", "")

        if width < self._min_width or height < self._min_height:
            logger.info(
                "跳过小尺寸图片",
                image_id=image.image_id,
                width=width,
                height=height,
            )
            return _ImageResult(image, "", "", "", skipped=True)

        source_hash = _file_digest(source)
        cached = _load_sidecar(source)
        if cached and cached.get("source_hash") == source_hash and cached.get("url"):
            return _ImageResult(
                image,
                str(cached.get("title", "")),
                str(cached.get("description", "")),
                str(cached["url"]),
            )

        title, description = self._describe(source, image)
        if not title:
            title = image.image_id

        compressed = _compress_image(
            source,
            max_width=self._max_width,
            quality=self._jpeg_quality,
        )
        object_key = f"{doc_id}/{image.image_id}.jpg"
        try:
            url = self._object_store.upload_image(compressed, object_key)
        except ShopkeeperBrainError as error:
            logger.error(
                "图片上传失败",
                image_id=image.image_id,
                error=str(error),
            )
            return _ImageResult(image, title, description, "")

        _save_sidecar(
            source,
            {
                "source_hash": source_hash,
                "title": title,
                "description": description,
                "url": url,
            },
        )
        return _ImageResult(image, title, description, url)

    def _describe(self, source: Path, image: ParsedImage) -> tuple[str, str]:
        """调用视觉模型；失败时返回空标题，让调用方使用通用占位。"""
        if self._describer_failed:
            return "", ""
        try:
            description = self._describer.describe(source)
        except ShopkeeperBrainError as error:
            logger.error(
                "图片描述失败，后续图片将跳过视觉模型",
                image_id=image.image_id,
                error=str(error),
            )
            self._describer_failed = True
            return "", ""
        return description.title, description.description


def _format_markdown(result: _ImageResult) -> str:
    """把图片处理结果写成 Markdown。"""
    title = result.title.replace("]", "】").replace("\n", " ")
    lines = [f"![{title}]({result.url})"]
    if result.description:
        lines.append(f"> 图片说明：{result.description}")
    return "\n".join(lines)


def _compress_image(source: Path, *, max_width: int, quality: int) -> Path:
    """压缩图片为 JPEG，返回压缩后的路径。

    图片统一转 JPEG 有两个原因：浏览器兼容性最好；MinIO 上传时只需一种
    content-type。透明背景转白底，避免 PNG 转 JPEG 后出现黑块。
    """
    target_dir = source.parent / "compressed"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{source.stem}.jpg"
    try:
        with PillowImage.open(source) as picture:
            image = picture.convert("RGBA")
            background = PillowImage.new("RGB", image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[-1])
            if background.width > max_width:
                ratio = max_width / background.width
                background = background.resize(
                    (max_width, max(1, round(background.height * ratio))),
                    PillowImage.Resampling.LANCZOS,
                )
            background.save(target, "JPEG", quality=quality, optimize=True)
    except OSError:
        # 读不了或转码失败时退回原图；上传阶段可能仍能成功（如本来就是 JPEG）。
        return source
    return target


def _file_digest(path: Path) -> str:
    """计算图片字节哈希，用于描述缓存失效判断。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sidecar_path(source: Path) -> Path:
    """图片描述缓存文件路径。"""
    return source.with_suffix(".desc.json")


def _load_sidecar(source: Path) -> dict[str, object] | None:
    """读取图片描述缓存。损坏时当作不存在。"""
    path = _sidecar_path(source)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _save_sidecar(source: Path, payload: dict[str, object]) -> None:
    """写入图片描述缓存。失败只告警，不影响索引。"""
    try:
        _sidecar_path(source).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as error:
        logger.warning(
            "图片描述缓存写入失败",
            path=str(_sidecar_path(source)),
            error=str(error),
        )
