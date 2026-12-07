"""LLM 抽取器的单元测试。

覆盖重点：窗口聚合、单窗口失败降级、缓存、逐切片 entity_ids 过滤。
这些行为不依赖真实模型或 Neo4j，用替身即可完整验证。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shopkeeper_brain.core.chunk import Chunk, ChunkMetadata
from shopkeeper_brain.generation.base import BaseLLM, LLMMessage
from shopkeeper_brain.knowledge_graph.llm_extractor import LLMEntityExtractor


class _FakeLLM(BaseLLM):
    """按顺序返回预置文本，并记录调用次数。"""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "fake/model"

    def chat(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls += 1
        if not self._responses:
            return json.dumps({"entities": [], "relations": []})
        return self._responses.pop(0)


def _chunk(
    index: int,
    text: str,
    *,
    heading: str = "第3章 > 3.2 硬件安装 > 内存",
    file_name: str = "G540用户指南.pdf",
    doc_id: str = "doc-1",
) -> Chunk:
    return Chunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=f"{doc_id}_c{index:04d}",
            doc_id=doc_id,
            chunk_index=index,
            file_name=file_name,
            heading_path=heading,
            char_count=len(text),
        ),
    )


def _payload(
    entities: list[dict[str, str]],
    relations: list[dict[str, Any]] | None = None,
) -> str:
    return json.dumps(
        {"entities": entities, "relations": relations or []},
        ensure_ascii=False,
    )


def test_same_heading_chunks_share_one_window() -> None:
    """同一小节的连续切片必须合并成一次 LLM 调用。"""
    llm = _FakeLLM(
        [
            _payload(
                [
                    {"type": "Component", "name": "内存条", "mention": "内存条"},
                ]
            )
        ]
    )
    extractor = LLMEntityExtractor(llm, window_chars=500)

    results = extractor.extract_batch(
        [
            _chunk(0, "内存条需要断电后安装。"),
            _chunk(1, "安装内存条时注意卡扣方向。"),
        ]
    )

    assert llm.calls == 1
    assert len(results) == 2
    # 两块都提到「内存条」，因此都带回实体 ID；型号锚点来自文件名，
    # 两块都属于 G540 这份文档。
    assert results[0].entity_ids == ("Product:g540", "Component:内存条")
    assert results[1].entity_ids == ("Product:g540", "Component:内存条")


def test_entity_ids_are_filtered_per_chunk() -> None:
    """窗口级实体不能无条件写进同窗口的每个切片。"""
    llm = _FakeLLM(
        [
            _payload(
                [
                    {"type": "Component", "name": "内存条", "mention": "内存条"},
                    {"type": "Fault", "name": "E4", "mention": "E4"},
                ]
            )
        ]
    )
    extractor = LLMEntityExtractor(llm, window_chars=500)

    results = extractor.extract_batch(
        [
            _chunk(0, "内存条需要断电后安装。"),
            _chunk(1, "故障码 E4 表示排水异常。"),
        ]
    )

    assert results[0].entity_ids == ("Product:g540", "Component:内存条")
    assert "Fault:g540:e4" in results[1].entity_ids


def test_heading_change_starts_new_window() -> None:
    """跨小节的切片不能合并，否则关系会错挂到别的主题上。"""
    llm = _FakeLLM([_payload([]), _payload([])])
    extractor = LLMEntityExtractor(llm, window_chars=500)

    extractor.extract_batch(
        [
            _chunk(0, "内存条安装说明。", heading="第3章 > 内存"),
            _chunk(1, "排水泵清理说明。", heading="第4章 > 排水泵"),
        ]
    )

    assert llm.calls == 2


def test_length_limit_splits_window() -> None:
    """超过窗口长度必须拆成两次调用。"""
    llm = _FakeLLM([_payload([]), _payload([])])
    extractor = LLMEntityExtractor(llm, window_chars=10)

    extractor.extract_batch(
        [
            _chunk(0, "一二三四五六七八九十"),
            _chunk(1, "甲乙丙丁戊己庚辛壬癸"),
        ]
    )

    assert llm.calls == 2


def test_invalid_json_retries_once_then_returns_empty() -> None:
    """结构解析连续失败时返回空结果，不能抛出中断整批索引。"""
    llm = _FakeLLM(["不是 JSON", "还不是 JSON"])
    extractor = LLMEntityExtractor(llm)

    results = extractor.extract_batch([_chunk(0, "内存条安装说明。")])

    assert llm.calls == 2
    # 抽取失败时连锚点也不写：避免 entity_ids 指向图里不存在的节点。
    assert results[0].entity_ids == ()


def test_first_failure_retries_and_succeeds() -> None:
    """第一次格式漂移后重试成功，结果必须保留。"""
    llm = _FakeLLM(
        [
            "```json\n{broken}\n```",
            _payload(
                [
                    {"type": "Component", "name": "内存条", "mention": "内存条"},
                ]
            ),
        ]
    )
    extractor = LLMEntityExtractor(llm)

    results = extractor.extract_batch([_chunk(0, "内存条安装说明。")])

    assert llm.calls == 2
    assert results[0].entity_ids == ("Product:g540", "Component:内存条")


def test_cache_prevents_second_llm_call(tmp_path: Path) -> None:
    """相同窗口文本第二次抽取必须直接命中缓存。"""
    llm = _FakeLLM(
        [
            _payload(
                [
                    {"type": "Component", "name": "内存条", "mention": "内存条"},
                ]
            )
        ]
    )
    extractor = LLMEntityExtractor(llm, cache_dir=tmp_path)
    chunk = _chunk(0, "内存条安装说明。")

    first = extractor.extract_batch([chunk])
    second = extractor.extract_batch([chunk])

    assert llm.calls == 1
    assert first[0].entity_ids == second[0].entity_ids


def test_model_and_fault_anchors_are_deterministic() -> None:
    """型号来自文件名，故障码在故障上下文中被锚定并做型号作用域。"""
    llm = _FakeLLM([_payload([])])
    extractor = LLMEntityExtractor(llm)

    results = extractor.extract_batch(
        [
            _chunk(
                0,
                "故障码 E4 表示排水泵堵塞。",
                file_name="华为擎云G540用户指南.pdf",
            )
        ]
    )

    assert "Product:g540" in results[0].entity_ids
    assert "Fault:g540:e4" in results[0].entity_ids


def test_code_without_fault_context_is_not_anchored() -> None:
    """规格参数里的普通记号不能被写成故障节点。"""
    llm = _FakeLLM([_payload([])])
    extractor = LLMEntityExtractor(llm)

    results = extractor.extract_batch([_chunk(0, "支持 USB3.0 接口与 A4 纸打印。")])

    # 只剩来自文件名的基础型号锚点，规格记号没有变成故障节点。
    assert results[0].entity_ids == ("Product:g540",)


def test_document_model_discovered_from_head_text() -> None:
    """文件名无型号时，必须从正文首屏发现型号并锚定到整篇文档每个切片。"""
    llm = _FakeLLM([_payload([])])
    extractor = LLMEntityExtractor(llm)
    chunks = [
        _chunk(
            0,
            "RS-12 数字万用表 用户手册 封面 型号 RS-12",
            file_name="万用表的使用.pdf",
            doc_id="doc-wnm",
        ),
        _chunk(
            1,
            "测量直流电压时将旋钮拨到 V 档位。",
            file_name="万用表的使用.pdf",
            doc_id="doc-wnm",
            heading="第2章 > 直流电压测量",
        ),
    ]

    results = extractor.extract_batch(chunks)

    # 首屏发现 RS-12 后，即便正文没重复写型号的切片也必须挂上产品锚点。
    assert results[0].entity_ids == ("Product:rs-12",)
    assert results[1].entity_ids == ("Product:rs-12",)


def test_document_model_ignores_image_urls() -> None:
    """图片 URL 中的 doc_id 与文件名不能被当成产品型号。"""
    llm = _FakeLLM([_payload([])])
    extractor = LLMEntityExtractor(llm)
    chunk = _chunk(
        0,
        "![标志](http://localhost:9000/shopkeeper-images/"
        "dda777da-8ba9-502b-a292-6d958267bbb0/p001_i000.jpg)\n"
        "使用说明书\nRS-12\n数字万用表",
        file_name="万用表的使用.pdf",
        doc_id="doc-wnm",
    )

    results = extractor.extract_batch([chunk])

    assert results[0].entity_ids == ("Product:rs-12",)


def test_one_invalid_relation_does_not_discard_window() -> None:
    """单条关系类型标错时，只丢该关系，实体与合法关系必须保留。"""
    payload = json.dumps(
        {
            "entities": [
                {"type": "Product", "name": "RS-12", "mention": "RS-12"},
                {
                    "type": "Feature",
                    "name": "非接触交流电压测量",
                    "mention": "非接触交流电压测量",
                },
            ],
            "relations": [
                {
                    "source": "RS-12",
                    "source_type": "Product",
                    "relation": "has_feature",
                    "target": "非接触交流电压测量",
                    "target_type": "Feature",
                    "evidence": "RS-12 支持非接触交流电压测量",
                    "confidence": 0.9,
                },
                # 头实体类型写成 Feature，违反 has_component 的端点约束。
                {
                    "source": "非接触交流电压测量",
                    "source_type": "Feature",
                    "relation": "has_component",
                    "target": "RS-12",
                    "target_type": "Product",
                    "evidence": "RS-12 支持非接触交流电压测量",
                    "confidence": 0.8,
                },
            ],
        },
        ensure_ascii=False,
    )
    llm = _FakeLLM([payload])
    extractor = LLMEntityExtractor(llm)

    results = extractor.extract_batch(
        [
            _chunk(
                0,
                "RS-12 支持非接触交流电压测量。",
                file_name="万用表的使用.pdf",
                doc_id="doc-wnm",
            )
        ]
    )

    assert llm.calls == 1
    assert "Feature:非接触交流电压测量" in results[0].entity_ids
