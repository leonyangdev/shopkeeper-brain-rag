"""MinerU 解析器（可选，高精度 OCR + 表格识别）。

职责：调用本地安装的 `mineru` 命令把扫描件转成 Markdown，并在其输出中
      恢复页边界。

在分层中的位置：能力层 parsing 的具体实现，实现 `BaseParser` 契约。

设计要点：
- **为什么是「可选适配器」而不是硬依赖**：MinerU 4.x 依赖 PyTorch 与一组
  版面模型，安装体积与首次启动成本都远高于 RapidOCR。阶段 1 的目标是让
  8 份扫描件稳定入库，RapidOCR 已经满足；MinerU 的价值在表格结构还原，
  等到阶段 2 评测 `table_figure` 维度时再按需启用更合理。
- **为什么用子进程调用 CLI 而不是 Python API**：MinerU 的内部 API 在 2.x→4.x
  之间反复变动，CLI 参数反而是最稳定的契约。子进程还能隔离它的依赖冲突。
- **页码恢复策略**：MinerU 的主产物 Markdown 不保留页边界，但它同时输出
  `*_content_list.json`，其中每个条目带 `page_idx`。按 `page_idx` 分组即可
  恢复页边界。若该文件缺失（版本差异），退化为「整篇一页」并在日志中警告 ——
  这会让所有 chunk 的 `page_no=1`，属于可见的降级，而不是静默错误。
- **本机未安装 MinerU 时不会走到这里**：工厂检测不到命令会自动回退 RapidOCR。
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from shopkeeper_brain.core.document import ParsedDocument, ParsedPage
from shopkeeper_brain.core.enums import ParseMethod, ParseStatus
from shopkeeper_brain.exceptions import ParsingError
from shopkeeper_brain.parsing.base import BaseParser
from shopkeeper_brain.parsing.markdown_builder import LayoutLine, MarkdownBuilder
from shopkeeper_brain.parsing.parsed_cache import ParsedCache
from shopkeeper_brain.utils.hashing import file_hash
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class MineruParser(BaseParser):
    """调用 MinerU CLI 的扫描件解析器。"""

    ENGINE_NAME = "mineru"
    # 缓存键里的 dpi 对 MinerU 无意义（渲染分辨率由它自己决定），
    # 固定为 0 让键结构与其他引擎一致。
    _CACHE_DPI = 0

    def __init__(
        self,
        cache: ParsedCache,
        command: str = "mineru",
        timeout_seconds: int = 1800,
    ) -> None:
        """初始化。

        Args:
            cache: 解析缓存。
            command: MinerU 可执行文件名或绝对路径。
            timeout_seconds: 单份文档的超时。60 页扫描件在 CPU 上可能跑十几
                分钟，默认值留足余量；超时视为失败而不是无限等待。
        """
        self._cache = cache
        self._command = command
        self._timeout_seconds = timeout_seconds

    @property
    def method(self) -> ParseMethod:
        return ParseMethod.MINERU

    @staticmethod
    def is_available(command: str = "mineru") -> bool:
        """检查 MinerU 命令是否可用。"""
        return shutil.which(command) is not None

    def parse(self, pdf_path: Path) -> ParsedDocument:
        """解析扫描件。

        Args:
            pdf_path: PDF 路径。

        Returns:
            解析产物。

        Raises:
            ParsingError: MinerU 未安装、执行失败或超时。
        """
        digest = file_hash(pdf_path.read_bytes())
        cached = self._cache.load(digest, self.ENGINE_NAME, self._CACHE_DPI)
        if cached is not None:
            logger.info("命中 MinerU 缓存", file=pdf_path.name)
            return cached

        if not self.is_available(self._command):
            raise ParsingError(
                f"未找到 MinerU 命令 `{self._command}`，"
                "请安装后再设 OCR_ENGINE=mineru，或改用 rapidocr。"
            )

        with tempfile.TemporaryDirectory(prefix="shopkeeper-mineru-") as output_dir:
            self._run(pdf_path, Path(output_dir))
            markdown_path = self._pick_markdown(Path(output_dir), pdf_path)
            raw_markdown = markdown_path.read_text(encoding="utf-8")
            content_list = self._load_content_list(markdown_path)

        pages, markdown, page_offsets = self._rebuild_structure(
            raw_markdown, content_list, file_name=pdf_path.name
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
        )
        if char_count > 0:
            self._cache.save(document, self.ENGINE_NAME, self._CACHE_DPI)
        return document

    def _run(self, pdf_path: Path, output_dir: Path) -> None:
        """执行 MinerU 命令。

        Args:
            pdf_path: 输入 PDF。
            output_dir: 输出目录。

        Raises:
            ParsingError: 命令失败或超时。
        """
        command = [
            self._command,
            "-p",
            str(pdf_path),
            "-o",
            str(output_dir),
            # auto 让 MinerU 自行判断是否需要 OCR；对纯文字 PDF 它也能处理，
            # 但本项目只在扫描件上走这条路径。
            "-m",
            "auto",
        ]
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ParsingError(
                f"MinerU 执行失败：{pdf_path.name}（{error}）"
            ) from error
        if completed.returncode != 0:
            raise ParsingError(
                f"MinerU 退出码 {completed.returncode}：{pdf_path.name}；"
                f"stderr={completed.stderr[-500:]}"
            )

    @staticmethod
    def _pick_markdown(output_dir: Path, pdf_path: Path) -> Path:
        """从 MinerU 输出中挑选主 Markdown。

        MinerU 会按输入文件名建子目录，并在不同模式下产出同名文件。
        优先选与 PDF 同名的 Markdown，否则取体积最大的那个 —— 主文档
        总比中间产物大。

        Args:
            output_dir: MinerU 输出根目录。
            pdf_path: 输入 PDF。

        Returns:
            主 Markdown 路径。

        Raises:
            ParsingError: 输出目录里没有 Markdown。
        """
        candidates = list(output_dir.rglob("*.md"))
        if not candidates:
            raise ParsingError(f"MinerU 未产出 Markdown：{pdf_path.name}")
        same_name = [path for path in candidates if path.stem == pdf_path.stem]
        if same_name:
            return same_name[0]
        return max(candidates, key=lambda path: path.stat().st_size)

    @staticmethod
    def _load_content_list(markdown_path: Path) -> list[dict[str, Any]] | None:
        """读取与主 Markdown 同目录的 content_list。

        Args:
            markdown_path: 主 Markdown 路径。

        Returns:
            条目列表；文件不存在或格式不符时返回 None。
        """
        candidates = list(markdown_path.parent.glob("*_content_list.json"))
        if not candidates:
            return None
        try:
            payload = json.loads(candidates[0].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return payload if isinstance(payload, list) else None

    @staticmethod
    def _rebuild_structure(
        raw_markdown: str,
        content_list: list[dict[str, Any]] | None,
        *,
        file_name: str,
    ) -> tuple[tuple[ParsedPage, ...], str, tuple[int, ...]]:
        """恢复逐页文本、Markdown 与页偏移。

        Args:
            raw_markdown: MinerU 原始 Markdown。
            content_list: content_list 条目；None 时退化为单页。
            file_name: 文件名词，仅用于日志。

        Returns:
            `(pages, markdown, page_offsets)`。
        """
        if not content_list:
            logger.warning(
                "MinerU 未提供 content_list，页码将全部退化为 1",
                file=file_name,
            )
            return (
                (ParsedPage(page_no=1, text=raw_markdown),),
                raw_markdown,
                (0,),
            )

        grouped: dict[int, list[str]] = {}
        for item in content_list:
            page_index = int(item.get("page_idx", 0))
            text = MineruParser._item_text(item)
            if text:
                grouped.setdefault(page_index, []).append(text)

        if not grouped:
            return (
                (ParsedPage(page_no=1, text=raw_markdown),),
                raw_markdown,
                (0,),
            )

        builder = MarkdownBuilder(body_font_size=None)
        pages: list[ParsedPage] = []
        for page_index in range(max(grouped) + 1):
            texts = grouped.get(page_index, [])
            page_text = "\n".join(texts)
            pages.append(ParsedPage(page_no=page_index + 1, text=page_text))
            builder.start_page()
            # MinerU 的文本条目可能本身已带 Markdown 标题语法，逐行交给
            # builder 会二次加 `#`。这里先去掉行首标记，再由编号规则统一识别。
            for line in page_text.splitlines():
                builder.add_line(_as_layout_line(line))

        markdown, page_offsets = builder.build()
        return tuple(pages), markdown, page_offsets

    @staticmethod
    def _item_text(item: dict[str, Any]) -> str:
        """提取 content_list 条目中的可读文本。"""
        for key in ("text", "table_body", "latex"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        captions: list[str] = []
        for key in ("img_caption", "table_caption", "table_footnote"):
            value = item.get(key)
            if isinstance(value, list):
                captions.extend(str(part) for part in value if str(part).strip())
        return "\n".join(captions)


def _as_layout_line(text: str) -> LayoutLine:
    """去掉 Markdown 标题前缀，转成版式行。"""
    stripped = text.strip()
    while stripped.startswith("#"):
        stripped = stripped[1:]
    return LayoutLine(text=stripped.strip())
