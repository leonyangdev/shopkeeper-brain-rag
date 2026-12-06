"""切片策略注册表与工厂的单元测试。

覆盖重点：
- 默认配置必须仍然装配 `RecursiveChunker`，行为与 v2.0 完全一致；
- `best_practice` 策略读取自己的独立参数；
- 未知策略必须在装配阶段报错并列出可选值；
- 自定义策略只需注册即可通过工厂使用，验证可插拔契约。
"""

import pytest

from shopkeeper_brain.chunking.best_practice import BestPracticeChunker
from shopkeeper_brain.chunking.factory import build_chunker
from shopkeeper_brain.chunking.recursive import RecursiveChunker
from shopkeeper_brain.chunking.registry import (
    available_chunk_strategies,
    register_chunker,
)
from shopkeeper_brain.config.settings import Settings
from shopkeeper_brain.core.document import (
    DocumentMetadata,
    ParsedDocument,
    ParsedPage,
)
from shopkeeper_brain.core.enums import ParseMethod
from shopkeeper_brain.exceptions import ConfigError


def _settings(**overrides: object) -> Settings:
    """构造不读 `.env` 的配置，保证测试不受本地环境影响。

    `.env` 之外，进程环境变量也可能注入 `CHUNK_STRATEGY`（本地重建时会把
    默认策略切到 best_practice）。这里显式锁定 recursive，再允许用例覆盖。
    """
    overrides.setdefault("chunk_strategy", "recursive")
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def _document(markdown: str) -> ParsedDocument:
    """构造测试用解析产物。"""
    return ParsedDocument(
        file_name="测试手册.pdf",
        file_hash="hash",
        pages=(ParsedPage(page_no=1, text=""),),
        markdown=markdown,
        page_offsets=(0,),
        parse_method=ParseMethod.PYMUPDF,
        char_count=len(markdown),
    )


def _metadata() -> DocumentMetadata:
    """构造最小文档元数据。"""
    return DocumentMetadata(
        doc_id="doc-1",
        file_hash="hash",
        content_hash="content",
        file_names=("测试手册.pdf",),
    )


def test_default_strategy_is_recursive() -> None:
    """默认配置必须仍然装配原递归切分器。"""
    # 先确认类默认值没有被本地 `.env` / 环境变量改写；再验证工厂装配。
    assert Settings.model_fields["chunk_strategy"].default == "recursive"
    assert isinstance(build_chunker(_settings()), RecursiveChunker)


def test_default_strategy_matches_direct_construction() -> None:
    """工厂装配结果与直接构造完全一致，证明默认行为未被改动。"""
    settings = _settings(chunk_size=120, chunk_overlap=20)
    document = _document("## 3.2 硬件安装\n\n" + "内存条安装前请断开电源。" * 20)

    from_factory = build_chunker(settings).chunk(document, _metadata())
    direct = RecursiveChunker(chunk_size=120, chunk_overlap=20).chunk(
        document, _metadata()
    )
    assert [chunk.text for chunk in from_factory] == [chunk.text for chunk in direct]


def test_best_practice_strategy_uses_own_parameters() -> None:
    """best_practice 使用独立配置，不受 CHUNK_SIZE 影响。"""
    settings = _settings(
        chunk_strategy="best_practice",
        chunk_size=500,
        chunk_overlap=80,
        best_practice_chunk_size=111,
        best_practice_chunk_overlap=11,
        # 关闭短块合并，长度上限才是硬约束，便于验证参数确实生效。
        best_practice_min_chunk_size=0,
    )
    chunker = build_chunker(settings)
    assert isinstance(chunker, BestPracticeChunker)

    document = _document("## 1.1 安装\n\n" + "内存条安装前请断开电源。" * 40)
    chunks = chunker.chunk(document, _metadata())
    assert len(chunks) > 1
    assert all(chunk.metadata.char_count <= 111 for chunk in chunks)


def test_unknown_strategy_raises_with_available_values() -> None:
    """未知策略立即报错，并列出可选值。"""
    with pytest.raises(ConfigError) as error:
        build_chunker(_settings(chunk_strategy="not_exists"))

    message = str(error.value)
    assert "not_exists" in message
    assert "recursive" in message
    assert "best_practice" in message


def test_builtin_strategies_are_registered() -> None:
    """内置策略必须在包导入时完成注册。"""
    assert {"recursive", "best_practice"} <= set(available_chunk_strategies())


def test_custom_strategy_can_be_plugged_in() -> None:
    """新增策略只需注册，工厂与流水线无需修改。"""

    @register_chunker("test_plug_in")
    def _build_test_chunker(settings: Settings) -> RecursiveChunker:
        return RecursiveChunker(chunk_size=42, chunk_overlap=0)

    chunker = build_chunker(_settings(chunk_strategy="test_plug_in"))
    assert isinstance(chunker, RecursiveChunker)

    document = _document("## 标题\n\n" + "甲乙丙丁。" * 50)
    chunks = chunker.chunk(document, _metadata())
    assert all(chunk.metadata.char_count <= 42 for chunk in chunks)
