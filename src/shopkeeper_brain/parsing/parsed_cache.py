"""解析产物缓存。

职责：把 OCR 结果按「文件哈希 + 引擎 + DPI」缓存到磁盘，并提供人工可读的
      Markdown 落盘。

在分层中的位置：能力层 parsing 的辅助模块，被 OCR 解析器使用。

设计要点：
- **为什么必须缓存 OCR**：8 份扫描件共 75 页，CPU 上 OCR 一次需要数分钟。
  重复执行索引脚本（改切片参数、重建 collection）时若重新 OCR，迭代速度会
  被完全拖垮。缓存键带上引擎与 DPI，是因为换引擎或提高分辨率后旧结果不再
  等价，必须重算。
- **为什么缓存 JSON 而不是只存 Markdown**：Markdown 丢掉了页边界，恢复
  `page_no` 就只能靠猜。缓存里同时保存逐页文本与页偏移，重新加载后得到的
  `ParsedDocument` 与首次解析完全一致。
- **为什么用文件哈希做键**：PDF 字节不变则内容一定不变，这是最稳的失效依据。
  用文件名做键会在文件被替换但同名时返回过期结果。
- **`cache_version` 的意义**：解析逻辑升级后（例如标题规则变化），旧缓存
  必须自动失效。版本号不匹配就当缓存不存在，避免「代码已改、数据还是旧的」。
"""

import json
from pathlib import Path

from shopkeeper_brain.core.document import ParsedDocument, ParsedImage, ParsedPage
from shopkeeper_brain.core.enums import ParseMethod, ParseStatus
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 缓存结构版本。修改 ParsedDocument 的序列化字段或解析规则时递增。
CACHE_VERSION = 1

# 文件名里不能出现的字符（Windows 兼容起见一并替换，项目虽在 macOS 开发，
# 但语料可能来自任意系统，缓存目录也可能被同步到其他平台）。
_UNSAFE_FILE_CHARS = '<>:"/\\|?*\n\r\t'


class ParsedCache:
    """解析产物磁盘缓存。"""

    def __init__(self, cache_dir: Path) -> None:
        """初始化缓存。

        Args:
            cache_dir: 缓存目录，通常是 `data/parsed`。
        """
        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, file_hash: str, engine: str, dpi: int) -> Path:
        """计算缓存文件路径。"""
        return self._cache_dir / f"{file_hash}.{engine}.dpi{dpi}.json"

    def load(
        self,
        file_hash: str,
        engine: str,
        dpi: int,
    ) -> ParsedDocument | None:
        """读取缓存。

        Args:
            file_hash: PDF 字节哈希。
            engine: OCR 引擎名，如 `rapidocr`。
            dpi: 渲染分辨率。

        Returns:
            命中的解析产物；未命中、版本不符或文件损坏时返回 None。
            损坏的缓存不应让索引失败 —— 丢掉重算即可。
        """
        path = self._path(file_hash, engine, dpi)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("cache_version") != CACHE_VERSION:
                logger.info("解析缓存版本不符，将重新解析", path=str(path))
                return None
            return ParsedDocument(
                file_name=payload["file_name"],
                file_hash=payload["file_hash"],
                pages=tuple(
                    ParsedPage(page_no=page["page_no"], text=page["text"])
                    for page in payload["pages"]
                ),
                markdown=payload["markdown"],
                page_offsets=tuple(payload["page_offsets"]),
                parse_method=ParseMethod(payload["parse_method"]),
                parse_status=ParseStatus(payload["parse_status"]),
                char_count=payload["char_count"],
                images=tuple(
                    ParsedImage(
                        image_id=image["image_id"],
                        page_no=image["page_no"],
                        markdown_ref=image["markdown_ref"],
                        file_path=image["file_path"],
                        bbox=tuple(image.get("bbox", ())),
                        width=image.get("width", 0),
                        height=image.get("height", 0),
                    )
                    for image in payload.get("images", [])
                ),
            )
        except (OSError, KeyError, ValueError, TypeError) as error:
            logger.warning("解析缓存损坏，将重新解析", path=str(path), error=str(error))
            return None

    def save(self, document: ParsedDocument, engine: str, dpi: int) -> None:
        """写入缓存。

        Args:
            document: 解析产物。
            engine: OCR 引擎名。
            dpi: 渲染分辨率。
        """
        payload = {
            "cache_version": CACHE_VERSION,
            "file_name": document.file_name,
            "file_hash": document.file_hash,
            "pages": [
                {"page_no": page.page_no, "text": page.text} for page in document.pages
            ],
            "markdown": document.markdown,
            "page_offsets": list(document.page_offsets),
            "parse_method": str(document.parse_method),
            "parse_status": str(document.parse_status),
            "char_count": document.char_count,
            "images": [
                {
                    "image_id": image.image_id,
                    "page_no": image.page_no,
                    "markdown_ref": image.markdown_ref,
                    "file_path": image.file_path,
                    "bbox": list(image.bbox),
                    "width": image.width,
                    "height": image.height,
                }
                for image in document.images
            ],
        }
        path = self._path(document.file_hash, engine, dpi)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("解析缓存已写入", path=str(path))

    def write_markdown(self, document: ParsedDocument) -> Path:
        """把解析产物写成人工可读的 Markdown。

        这是给人和评测出题用的旁路产物，不参与索引。文件名取原文件名
        （不含扩展名），这样打开 `data/parsed/` 时能直接按手册名找到内容。

        Args:
            document: 解析产物。

        Returns:
            写入的 Markdown 路径。
        """
        stem = Path(document.file_name).stem
        safe_stem = (
            "".join(
                "_" if char in _UNSAFE_FILE_CHARS else char for char in stem
            ).strip()
            or document.file_hash[:12]
        )
        path = self._cache_dir / f"{safe_stem}.md"
        path.write_text(document.markdown, encoding="utf-8")
        return path
