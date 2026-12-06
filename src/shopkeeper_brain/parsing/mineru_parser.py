"""MinerU 解析器（可选，高精度版面 + 表格 + 图片抽取）。

职责：调用本机安装的 MinerU 4.x 命令把 PDF 解析成 zip，读取其中的
      middle JSON、Markdown 与图片，恢复逐页文本、页偏移和图片清单。

在分层中的位置：能力层 parsing 的具体实现，实现 `BaseParser` 契约。

设计要点：
- **为什么是「可选适配器」而不是硬依赖**：MinerU 依赖 PyTorch 与一组版面
  模型，安装体积与首次启动成本都远高于 RapidOCR。项目通过子进程调用它的
  CLI，不 import 它的 Python 包，因此不需要把它写进 `pyproject.toml`；
  本机用 `uv tool install mineru` 隔离安装即可。
- **v2.1 起它有两种用法**：默认仍作为扫描件 OCR 引擎；设置
  `PARSER_STRATEGY=mineru` 后，`MineruDocumentParser` 会让所有 PDF
  都走这条路径，用 MinerU 的版面模型替代 PyMuPDF 解析。
- **为什么用 `mineru-kit parse` 而不是 `mineru parse`**：
  `mineru parse` 走的是文档库（doclib）语义，默认只解析前 10 页，并且
  依赖常驻服务；`mineru-kit parse` 是无状态批处理入口，默认解析全部页面，
  更符合「一份 PDF 一个子进程」的索引流水线。
- **为什么用 `-f zip` 而不是 `-f middle_json`**：middle JSON 的
  `image_body` 只有 `image_path` 字符串，图片本身不在输出目录里；zip 会
  同时产出 `markdown.md`、`middle_json.json` 与 `images/`，是唯一能拿到
  原图的格式。图片后续要交给视觉模型描述并上传 MinIO，不能丢。
- **图片落盘而不是留在临时目录**：MinerU 输出目录在 `with TemporaryDirectory`
  里，函数返回即删除。解析阶段把图片复制到 `data/images/{file_hash}/`，
  缓存命中时也能直接复用；视觉描述与上传由编排层负责，解析层不依赖
  MinIO / 视觉模型，保持分层干净。
- **4.x 输出格式**：middle JSON 顶层有 `pages`，每页带 `page_idx` 与
  `blocks`。按 `page_idx` 排序恢复页边界；`paragraph_title` 自带 `level`，
  直接用作标题层级。
- **噪声过滤**：`footer / page_number` 两类块是页脚与页码，进入检索语料
  只会制造噪音，直接丢弃。`header` 不能整类丢弃 —— MinerU 会把正文
  （例如「注释」和项目符号段落）误判成 header，整类过滤会丢原文；
  这里按「同一文本在文档中出现 3 次以上」识别真正的页眉，只丢弃重复项。
"""

import json
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from shopkeeper_brain.core.document import ParsedDocument, ParsedImage, ParsedPage
from shopkeeper_brain.core.enums import ParseMethod, ParseStatus
from shopkeeper_brain.exceptions import ParsingError
from shopkeeper_brain.parsing.base import BaseParser
from shopkeeper_brain.parsing.heading_detector import infer_heading_level
from shopkeeper_brain.parsing.markdown_builder import LayoutLine, MarkdownBuilder
from shopkeeper_brain.parsing.parsed_cache import ParsedCache
from shopkeeper_brain.utils.hashing import file_hash
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 页脚、页码：对检索没有价值，且会污染切片文本。
_IGNORED_BLOCK_TYPES = frozenset({"footer", "page_number"})

# MinerU 会把真正的页眉和部分正文都标成 header，不能整类丢弃。
_HEADER_BLOCK_TYPE = "header"

# 同一 header 文本出现达到该次数，才视为跨页重复的页眉。
# 阈值 3 是在 hak180 上总结的：正文误判的 header 通常只出现一次，
# 而真正的页眉会在整份手册的多数页面重复。
_REPEATED_HEADER_THRESHOLD = 3

# MinerU 4 用该类型标记章节标题，并在块上给出 level。
_TITLE_BLOCK_TYPE = "paragraph_title"

# 图片块类型；其内容里带 `image_path`，需要复制到持久目录。
_IMAGE_BLOCK_TYPE = "image"

# 标题块没有显式 level、编号规则也无法判断时使用的兜底层级。
# 选二级而不是一级：一级通常留给文档标题，滥用会让 heading_path 过深。
_DEFAULT_TITLE_LEVEL = 2

# 允许从 MinerU 输出中复制的图片后缀。其他后缀（如 svg）暂不处理，
# 避免视觉模型/浏览器兼容性不确定。
_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})


class MineruParser(BaseParser):
    """调用 MinerU 4.x `mineru-kit parse -f zip` 的解析器。"""

    # 缓存键里的引擎名带上版本语义：zip 输出与旧 middle_json-only 的
    # 产物不同（多了图片清单），沿用旧名字会让历史缓存缺少图片。
    # v2 后缀：header 过滤规则从「整类丢弃」改为「只丢弃重复页眉」，
    # 解析结果会变，必须让旧缓存失效，否则重建时仍会拿到丢正文的版本。
    ENGINE_NAME = "mineru4_zip_v2"
    # 缓存键里的 dpi 对 MinerU 无意义（渲染分辨率由它自己决定），
    # 固定为 0 让键结构与其他引擎一致。
    _CACHE_DPI = 0

    def __init__(
        self,
        cache: ParsedCache,
        command: str = "mineru-kit",
        timeout_seconds: int = 1800,
        tier: str = "standard",
        image_staging_dir: Path | None = None,
        ocr_mode: str = "auto",
    ) -> None:
        """初始化。

        Args:
            cache: 解析缓存。
            command: MinerU 可执行文件名或绝对路径。默认 `mineru-kit`，
                它是无状态批处理入口；`mineru` 是文档库入口，默认只解析
                前 10 页，不适合索引流水线。
            timeout_seconds: 单份文档的超时。60 页扫描件在 CPU 上可能跑
                十几分钟，默认值留足余量；超时视为失败而不是无限等待。
            tier: 解析档位（flash/basic/standard/advanced）。必须与本地
                已下载的模型档位匹配；传空字符串表示交给 CLI 自动选择。
            image_staging_dir: 图片持久化目录。省略时用临时目录，图片会随
                临时目录删除 —— 只适合不关心图片的测试。
            ocr_mode: MinerU 的 OCR 模式（auto/txt/ocr）。auto 让 MinerU
                自行判断，数字版 PDF 在个别页上可能卡住；超时后会改用
                txt 模式重试一次，但仍然是 MinerU，不回退到旧 OCR 引擎。
        """
        self._cache = cache
        self._command = command
        self._timeout_seconds = timeout_seconds
        self._tier = tier
        self._image_staging_dir = image_staging_dir
        self._ocr_mode = ocr_mode

    @property
    def method(self) -> ParseMethod:
        return ParseMethod.MINERU

    @staticmethod
    def is_available(command: str = "mineru-kit") -> bool:
        """检查 MinerU 命令是否可用。"""
        return shutil.which(command) is not None

    def parse(self, pdf_path: Path) -> ParsedDocument:
        """解析一份 PDF。

        Args:
            pdf_path: PDF 路径。

        Returns:
            解析产物，包含逐页文本、Markdown、页偏移与图片清单。

        Raises:
            ParsingError: MinerU 未安装、执行失败、输出缺失或超时。
        """
        digest = file_hash(pdf_path.read_bytes())
        cached = self._cache.load(digest, self.ENGINE_NAME, self._CACHE_DPI)
        if cached is not None:
            logger.info("命中 MinerU 缓存", file=pdf_path.name)
            return cached

        if not self.is_available(self._command):
            raise ParsingError(
                f"未找到 MinerU 命令 `{self._command}`，"
                "请执行 `uv tool install mineru` 后重试，"
                "或将 PARSER_STRATEGY 改回 auto。"
            )

        with tempfile.TemporaryDirectory(prefix="shopkeeper-mineru-") as temporary_dir:
            output_dir = Path(temporary_dir)
            self._run(pdf_path, output_dir)
            extracted_dir = self._extract_zip(output_dir)
            payload = self._load_payload(extracted_dir, pdf_path)
            pages, markdown, page_offsets, images = self._rebuild_structure(
                payload,
                image_source_dir=extracted_dir,
                staging_dir=self._resolve_staging_dir(digest),
                file_hash=digest,
            )

        char_count = sum(len(page.text.strip()) for page in pages)
        empty_pages = sum(1 for page in pages if not page.text.strip())
        if char_count == 0:
            status = ParseStatus.FAILED
        elif empty_pages:
            status = ParseStatus.PARTIAL
        else:
            status = ParseStatus.SUCCESS

        document = ParsedDocument(
            file_name=pdf_path.name,
            file_hash=digest,
            pages=pages,
            markdown=markdown,
            page_offsets=page_offsets,
            parse_method=self.method,
            parse_status=status,
            char_count=char_count,
            images=images,
        )
        # 图片存在但没有持久化目录时，图片路径指向即将删除的临时目录，
        # 写入缓存会产生「缓存命中但图片全丢」的坏状态；此时宁可不缓存。
        if char_count > 0 and (self._image_staging_dir is not None or not images):
            self._cache.save(document, self.ENGINE_NAME, self._CACHE_DPI)
        return document

    def _resolve_staging_dir(self, digest: str) -> Path | None:
        """计算图片持久化目录。

        Args:
            digest: PDF 字节哈希。

        Returns:
            目录路径；未配置时为 None，图片只留在临时目录。
        """
        if self._image_staging_dir is None:
            return None
        # 转绝对路径后写入解析缓存：缓存可能在不同工作目录下被读取，
        # 相对路径会因 cwd 变化而指向错误位置。
        return (self._image_staging_dir / digest).resolve()

    def _run(self, pdf_path: Path, output_dir: Path) -> None:
        """执行 MinerU 命令；超时后用 txt 模式重试一次。

        Args:
            pdf_path: 输入 PDF。
            output_dir: 输出目录。

        Raises:
            ParsingError: 命令失败或两次执行都超时。
        """
        try:
            self._execute(pdf_path, output_dir, self._ocr_mode)
            return
        except subprocess.TimeoutExpired as error:
            if self._ocr_mode == "txt":
                raise ParsingError(
                    f"MinerU 执行超时：{pdf_path.name}；"
                    f"txt 模式重试仍超过 {self._timeout_seconds} 秒"
                ) from error
            logger.warning(
                "MinerU 超时，改用 txt 模式重试（仍为 MinerU，不回退旧 OCR）",
                file=pdf_path.name,
                timeout_seconds=self._timeout_seconds,
                tier=self._tier,
            )
        except OSError as error:
            raise ParsingError(
                f"MinerU 执行失败：{pdf_path.name}（{error}）"
            ) from error

        # 第一次超时可能留下半个 zip；重试前清空，避免读到损坏产物。
        shutil.rmtree(output_dir, ignore_errors=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._execute(pdf_path, output_dir, "txt")
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ParsingError(
                f"MinerU 执行失败：{pdf_path.name}（{error}）"
            ) from error

    def _execute(self, pdf_path: Path, output_dir: Path, ocr_mode: str) -> None:
        """按指定 OCR 模式执行一次 MinerU。"""
        command = [
            self._command,
            "parse",
            str(pdf_path),
            "-o",
            str(output_dir),
            # 必须显式 all：`mineru parse`（doclib）默认只解析前 10 页，
            # 不写全量会把长手册的后半部分静默丢掉。
            "-p",
            "all",
            "-f",
            "zip",
        ]
        if self._tier:
            command.extend(["--tier", self._tier])
        command.extend(["--ocr-mode", ocr_mode])
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=self._timeout_seconds,
        )
        if completed.returncode != 0:
            raise ParsingError(
                f"MinerU 退出码 {completed.returncode}：{pdf_path.name}；"
                f"stderr={completed.stderr[-500:]}"
            )

    @staticmethod
    def _extract_zip(output_dir: Path) -> Path:
        """解压 MinerU 产出的 zip，返回解压目录。

        Args:
            output_dir: MinerU 输出根目录。

        Returns:
            解压后的目录。

        Raises:
            ParsingError: 未找到 zip 或压缩包损坏。
        """
        archives = list(output_dir.glob("*.zip"))
        if not archives:
            raise ParsingError(f"MinerU 未产出 zip：{output_dir}")
        target = output_dir / "extracted"
        target.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(archives[0]) as archive:
                for member in archive.infolist():
                    # 防止恶意 zip 用绝对路径或 `..` 写出目标目录。
                    member_path = Path(member.filename)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        continue
                    archive.extract(member, target)
        except (OSError, zipfile.BadZipFile) as error:
            raise ParsingError(
                f"MinerU 输出 zip 损坏：{archives[0]}（{error}）"
            ) from error
        return target

    @staticmethod
    def _load_payload(extracted_dir: Path, pdf_path: Path) -> dict[str, Any]:
        """从解压目录读取 middle JSON。

        Args:
            extracted_dir: 解压目录。
            pdf_path: 输入 PDF。

        Returns:
            解析后的 JSON 对象。

        Raises:
            ParsingError: 输出缺失、不是合法 JSON 或缺少 pages 字段。
        """
        candidates = list(extracted_dir.rglob("middle_json.json"))
        if not candidates:
            candidates = list(extracted_dir.rglob("*.json"))
        if not candidates:
            raise ParsingError(f"MinerU 未产出 JSON：{pdf_path.name}")
        json_path = candidates[0]
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ParsingError(
                f"MinerU 输出不是合法 JSON：{pdf_path.name}（{error}）"
            ) from error
        if not isinstance(payload, dict) or not isinstance(payload.get("pages"), list):
            raise ParsingError(
                f"MinerU 输出缺少 pages 字段：{pdf_path.name}；"
                "请确认使用的是 MinerU 4.x 与 -f zip。"
            )
        return payload

    @classmethod
    def _rebuild_structure(
        cls,
        payload: dict[str, Any],
        *,
        image_source_dir: Path,
        staging_dir: Path | None,
        file_hash: str,
    ) -> tuple[
        tuple[ParsedPage, ...],
        str,
        tuple[int, ...],
        tuple[ParsedImage, ...],
    ]:
        """从 middle JSON 恢复逐页文本、Markdown、页偏移与图片。

        Args:
            payload: MinerU 的 middle JSON。
            image_source_dir: 解压目录，图片相对路径的根。
            staging_dir: 图片持久化目录；None 时只保留临时路径。
            file_hash: PDF 字节哈希，用于图片目录命名。

        Returns:
            `(pages, markdown, page_offsets, images)`。
        """
        builder = MarkdownBuilder(body_font_size=None)
        pages: list[ParsedPage] = []
        images: list[ParsedImage] = []

        page_items = sorted(
            payload.get("pages", []),
            key=lambda item: int(item.get("page_idx", 0)),
        )
        # 先统计 header 文本出现次数：真正的页眉会跨页重复，正文误判通常只出现一次。
        header_counts = Counter(
            _header_key(block)
            for page_item in page_items
            for block in page_item.get("blocks", [])
            if str(block.get("type", "")) == _HEADER_BLOCK_TYPE
        )
        header_counts.pop("", None)
        for page_index, page_item in enumerate(page_items):
            page_no = int(page_item.get("page_idx", page_index)) + 1
            page_texts: list[str] = []
            layout_lines: list[LayoutLine] = []
            for block in page_item.get("blocks", []):
                block_type = str(block.get("type", ""))
                if block_type in _IGNORED_BLOCK_TYPES:
                    continue
                if (
                    block_type == _HEADER_BLOCK_TYPE
                    and header_counts[_header_key(block)] >= _REPEATED_HEADER_THRESHOLD
                ):
                    continue

                if block_type == _IMAGE_BLOCK_TYPE:
                    image = cls._materialize_image(
                        block,
                        page_no=page_no,
                        image_source_dir=image_source_dir,
                        staging_dir=staging_dir,
                        file_hash=file_hash,
                    )
                    if image is not None:
                        images.append(image)
                        # 用固定格式的占位行，编排层按 markdown_ref 定位替换。
                        layout_lines.append(
                            LayoutLine(
                                text=f"![{image.image_id}]({image.markdown_ref})"
                            )
                        )
                        caption = _image_caption(block)
                        if caption:
                            # 图注往往就是「图 1-1 内存条安装位置」这类高价值
                            # 检索文本，不能因为图片单独处理就丢掉。
                            page_texts.append(caption)
                            layout_lines.append(LayoutLine(text=caption))
                    continue

                text = _block_text(block)
                if not text:
                    continue
                page_texts.append(text)
                level = _heading_level(block, text)
                layout_lines.extend(_to_layout_lines(text, level))

            pages.append(ParsedPage(page_no=page_no, text="\n".join(page_texts)))
            builder.start_page()
            for line in layout_lines:
                builder.add_line(line)

        markdown, page_offsets = builder.build()
        return tuple(pages), markdown, page_offsets, tuple(images)

    @classmethod
    def _materialize_image(
        cls,
        block: dict[str, Any],
        *,
        page_no: int,
        image_source_dir: Path,
        staging_dir: Path | None,
        file_hash: str,
    ) -> ParsedImage | None:
        """把 MinerU 图片复制到持久目录，返回图片记录。

        Args:
            block: MinerU 的 image 块。
            page_no: 物理页码。
            image_source_dir: 解压目录。
            staging_dir: 持久化目录；None 时只返回临时路径。
            file_hash: PDF 字节哈希。

        Returns:
            图片记录；路径缺失或后缀不支持时返回 None。
        """
        for item in block.get("content") or []:
            if not isinstance(item, dict):
                continue
            relative_path = item.get("image_path")
            if not isinstance(relative_path, str) or not relative_path:
                continue
            source = image_source_dir / relative_path
            if not source.is_file() or source.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            block_index = int(block.get("index", 0))
            image_id = f"p{page_no:03d}_i{block_index:03d}"
            target = source
            if staging_dir is not None:
                staging_dir.mkdir(parents=True, exist_ok=True)
                target = staging_dir / f"{image_id}{source.suffix.lower()}"
                # 同一 PDF 重复解析时覆盖旧图，保证图片与最新版面一致。
                shutil.copy2(source, target)
            return ParsedImage(
                image_id=image_id,
                page_no=page_no,
                markdown_ref=relative_path,
                file_path=str(target),
                bbox=tuple(float(value) for value in block.get("bbox", ())),
            )
        return None


def _header_key(block: dict[str, Any]) -> str:
    """把 header 块压成用于计数的稳定文本。"""
    return " ".join(_block_text(block).split())


def _block_text(block: dict[str, Any]) -> str:
    """提取一个块中的可读文本。

    MinerU 的块内容是数组，同一个段落可能被拆成多个 text 片段（例如上标
    被单独标记）。这里按原顺序直接拼接，避免把「H」与「3」拆成两行。
    """
    parts: list[str] = []
    for item in block.get("content") or []:
        if isinstance(item, dict):
            text = _content_text(item.get("content"))
            if text:
                parts.append(text)
        elif isinstance(item, str) and item.strip():
            parts.append(item.strip())
    return "\n".join(parts).strip()


def _content_text(value: Any) -> str:
    """把 content 字段转成文本，兼容字符串与嵌套数组两种形态。

    目录块（index）的 content 是嵌套数组，必须递归展开，否则目录页会被
    整块丢掉。
    """
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "".join(_content_text(item) for item in value).strip()
    return ""


def _image_caption(block: dict[str, Any]) -> str:
    """提取图片块中的图注文本。

    MinerU 把图注单独放在 `image_caption` 类型的 content 里。图注通常包含
    「图 3-1 内存条安装位置」这类结构化信息，是图片内容之外最有检索价值的
    文本；只保留图片占位行会把它丢掉。
    """
    captions: list[str] = []
    for item in block.get("content") or []:
        if not isinstance(item, dict) or item.get("type") != "image_caption":
            continue
        caption = _content_text(item.get("content"))
        if caption:
            captions.append(caption)
    return " ".join(captions).strip()


def _heading_level(block: dict[str, Any], text: str) -> int | None:
    """判断块是否为标题并返回层级。

    Args:
        block: MinerU 块。
        text: 块文本。

    Returns:
        标题层级；正文返回 None。
    """
    if block.get("type") != _TITLE_BLOCK_TYPE:
        return None
    level = block.get("level")
    if isinstance(level, int) and 1 <= level <= 6:
        return level
    return infer_heading_level(text) or _DEFAULT_TITLE_LEVEL


def _to_layout_lines(text: str, level: int | None) -> list[LayoutLine]:
    """把块文本拆成版式行，标题层级只作用于第一行。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    result = [LayoutLine(text=lines[0], heading_level=level)]
    result.extend(LayoutLine(text=line) for line in lines[1:])
    return result
