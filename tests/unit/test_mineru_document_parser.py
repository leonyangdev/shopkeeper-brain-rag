"""MinerU 解析策略的单元测试。

覆盖重点：
- `MineruDocumentParser` 只是把解析工作委托给 MinerU，并写出可读 Markdown；
- 工厂能按 `PARSER_STRATEGY=mineru` 装配该策略，MinerU 缺失时明确报错；
- MinerU 输出里的原生标题层级必须被保留，供最佳实践切片策略使用；
- 不对真实 MinerU 命令产生依赖，全部用假解析器 / 临时目录。
"""

import json
import zipfile
from pathlib import Path

import pytest

from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.document import ParsedDocument, ParsedPage
from shopkeeper_brain.core.enums import ParseMethod, ParseStatus
from shopkeeper_brain.exceptions import ConfigError
from shopkeeper_brain.parsing.base import BaseParser, TextLayerReport
from shopkeeper_brain.parsing.factory import build_document_parser
from shopkeeper_brain.parsing.mineru_document_parser import MineruDocumentParser
from shopkeeper_brain.parsing.mineru_parser import MineruParser
from shopkeeper_brain.parsing.parsed_cache import ParsedCache


class _FakeDetector:
    """固定返回「有文字层」的探测器。"""

    def inspect(self, pdf_path: Path) -> TextLayerReport:
        return TextLayerReport(
            page_texts=("第一页",),
            page_count=1,
            char_count=3,
            empty_page_numbers=(),
            has_text_layer=True,
        )


class _FakeMineruParser(BaseParser):
    """返回固定解析产物的假 MinerU 解析器。"""

    @property
    def method(self) -> ParseMethod:
        return ParseMethod.MINERU

    def parse(self, pdf_path: Path) -> ParsedDocument:
        return ParsedDocument(
            file_name=pdf_path.name,
            file_hash="hash",
            pages=(ParsedPage(page_no=1, text="# 产品简介\n正文"),),
            markdown="# 产品简介\n正文\n",
            page_offsets=(0,),
            parse_method=ParseMethod.MINERU,
            parse_status=ParseStatus.SUCCESS,
            char_count=8,
        )


def _settings(parsed_dir: Path, **overrides: object) -> Settings:
    """构造不读 `.env` 的配置。"""
    return Settings(  # type: ignore[arg-type]
        _env_file=None,
        parsed_dir=parsed_dir,
        **overrides,
    )


def test_mineru_document_parser_delegates_and_writes_markdown(
    tmp_path: Path,
) -> None:
    """解析委托给 MinerU，并写出人工可读 Markdown。"""
    cache = ParsedCache(tmp_path)
    parser = MineruDocumentParser(
        detector=_FakeDetector(),  # type: ignore[arg-type]
        parser=_FakeMineruParser(),
        cache=cache,
    )
    pdf_path = tmp_path / "手册.pdf"
    pdf_path.write_bytes(b"%PDF-1.7")

    document = parser.parse(pdf_path)

    assert document.parse_method is ParseMethod.MINERU
    assert (tmp_path / "手册.md").read_text(encoding="utf-8") == "# 产品简介\n正文\n"


def test_mineru_document_parser_inspect_uses_detector(tmp_path: Path) -> None:
    """inspect 必须委托给探测器，供流水线计算文档 ID。"""
    parser = MineruDocumentParser(
        detector=_FakeDetector(),  # type: ignore[arg-type]
        parser=_FakeMineruParser(),
        cache=ParsedCache(tmp_path),
    )
    report = parser.inspect(tmp_path / "手册.pdf")

    assert report.has_text_layer is True
    assert report.page_texts == ("第一页",)


def test_factory_builds_mineru_strategy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PARSER_STRATEGY=mineru 且命令可用时装配 MinerU 策略。"""
    monkeypatch.setattr(
        MineruParser,
        "is_available",
        staticmethod(lambda command="mineru": True),
    )
    parser = build_document_parser(_settings(tmp_path, parser_strategy="mineru"))

    assert isinstance(parser, MineruDocumentParser)


def test_factory_rejects_missing_mineru(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """选择 MinerU 但命令不存在时直接报配置错误，不静默回退。"""
    monkeypatch.setattr(
        MineruParser,
        "is_available",
        staticmethod(lambda command="mineru": False),
    )
    with pytest.raises(ConfigError):
        build_document_parser(_settings(tmp_path, parser_strategy="mineru"))


def test_parse_runs_command_and_loads_middle_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """完整 parse 流程必须能解压并读取 MinerU 产出的 middle JSON。"""
    pdf_path = tmp_path / "手册.pdf"
    pdf_path.write_bytes(b"%PDF-1.7")
    cache = ParsedCache(tmp_path / "cache")
    staging_dir = tmp_path / "images"

    def _fake_run(self: MineruParser, pdf_path: Path, output_dir: Path) -> None:
        payload = {
            "pages": [
                {
                    "page_idx": 0,
                    "blocks": [
                        {
                            "type": "text",
                            "content": [{"type": "text", "content": "正文内容"}],
                        }
                    ],
                }
            ]
        }
        with zipfile.ZipFile(output_dir / "out.zip", "w") as archive:
            archive.writestr(
                "middle_json.json",
                json.dumps(payload, ensure_ascii=False),
            )

    monkeypatch.setattr(MineruParser, "_run", _fake_run)
    monkeypatch.setattr(
        MineruParser,
        "is_available",
        staticmethod(lambda command="mineru-kit": True),
    )

    document = MineruParser(cache, image_staging_dir=staging_dir).parse(pdf_path)

    assert document.char_count == 4
    assert document.pages[0].text == "正文内容"
    # 解析结果应写入缓存，第二次解析不再执行命令。
    assert list((tmp_path / "cache").glob("*.mineru4_zip.dpi0.json"))


def test_rebuild_structure_preserves_native_heading_level(tmp_path: Path) -> None:
    """MinerU 4 的 paragraph_title.level 必须直接变成 Markdown 标题层级。"""
    payload = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "header",
                        "content": [{"type": "text", "content": "页眉"}],
                    },
                    {
                        "type": "paragraph_title",
                        "level": 1,
                        "content": [{"type": "text", "content": "产品简介"}],
                    },
                    {
                        "type": "text",
                        "content": [{"type": "text", "content": "正文内容"}],
                    },
                    {
                        "type": "footer",
                        "content": [{"type": "text", "content": "页脚"}],
                    },
                ],
            },
            {
                "page_idx": 1,
                "blocks": [
                    {
                        "type": "paragraph_title",
                        "level": 2,
                        "content": [{"type": "text", "content": "安全须知"}],
                    },
                    {
                        "type": "text",
                        "content": [{"type": "text", "content": "第二条"}],
                    },
                ],
            },
        ]
    }

    pages, markdown, page_offsets, images = MineruParser._rebuild_structure(
        payload,
        image_source_dir=tmp_path,
        staging_dir=None,
        file_hash="hash",
    )

    assert markdown.startswith("# 产品简介\n")
    assert "## 安全须知\n" in markdown
    # 页眉、页脚、页码是噪音，不能进入检索语料。
    assert "页眉" not in markdown
    assert "页脚" not in markdown
    assert page_offsets == (0, len("# 产品简介\n正文内容\n"))
    assert pages[0].page_no == 1
    assert "正文内容" in pages[0].text
    assert "第二条" in pages[1].text
    assert images == ()


def test_rebuild_structure_falls_back_to_numbered_heading(tmp_path: Path) -> None:
    """标题块缺少 level 时，按编号规则推断层级。"""
    payload = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "paragraph_title",
                        "content": [{"type": "text", "content": "2.1 安装步骤"}],
                    }
                ],
            }
        ]
    }

    _, markdown, _, _ = MineruParser._rebuild_structure(
        payload,
        image_source_dir=tmp_path,
        staging_dir=None,
        file_hash="hash",
    )

    assert markdown.startswith("## 2.1 安装步骤")


def test_rebuild_structure_copies_images_and_emits_placeholder(
    tmp_path: Path,
) -> None:
    """图片必须复制到持久目录，并在 Markdown 中留下可替换的占位行。"""
    source_dir = tmp_path / "extracted"
    (source_dir / "images").mkdir(parents=True)
    (source_dir / "images" / "page_1_image_9.jpg").write_bytes(b"fake-jpeg")
    payload = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "image",
                        "index": 9,
                        "bbox": [0.1, 0.2, 0.5, 0.6],
                        "content": [
                            {
                                "type": "image_body",
                                "image_path": "images/page_1_image_9.jpg",
                                "content": "",
                            }
                        ],
                    }
                ],
            }
        ]
    }

    pages, markdown, _, images = MineruParser._rebuild_structure(
        payload,
        image_source_dir=source_dir,
        staging_dir=tmp_path / "staging",
        file_hash="hash",
    )

    assert "![p001_i009](images/page_1_image_9.jpg)" in markdown
    assert len(images) == 1
    assert images[0].image_id == "p001_i009"
    assert images[0].page_no == 1
    assert Path(images[0].file_path).is_file()
    assert pages[0].text == ""
