"""基于手册结构的本地实体关系抽取。

职责：读取故障表、型号对照表和明确的操作说明，保存可直接回查的切片出处。
在分层中的位置：知识图谱能力层，实现 BaseEntityExtractor。
设计要点：只从已识别的列名或明确句式建立关系。换成规则后覆盖更窄，但每条边
都能检查型号、行列和出处，索引可在没有云端模型的环境里运行。
"""

import json
import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from html import unescape
from itertools import groupby

from shopkeeper_brain.config.constants import (
    CHUNK_ENTITY_ID_MAX_BYTES,
    CHUNK_ENTITY_IDS_CAPACITY,
)
from shopkeeper_brain.core.chunk import Chunk
from shopkeeper_brain.core.graph import Entity, ExtractionResult, Relation
from shopkeeper_brain.knowledge_graph.base import BaseEntityExtractor
from shopkeeper_brain.knowledge_graph.model_tokens import (
    discover_document_model,
    model_candidates,
)
from shopkeeper_brain.knowledge_graph.schema import (
    EntityType,
    RelationType,
    build_entity_id,
)

_TABLE = re.compile(r"<table\b[^>]*>(.*?)</table\s*>", re.I | re.S)
_ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr\s*>", re.I | re.S)
_CELL = re.compile(r"<t[dh]\b([^>]*)>(.*?)</t[dh]\s*>", re.I | re.S)
_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_TABLE_TAG = re.compile(r"<table\b|</table\s*>", re.I)
_SPECIFICATION = re.compile(
    r"(?:默认\s*IP\s*地址|缺省\s*IP\s*地址|子网掩码|存储容量|额定电压)\s*(?:为\s*[:：]?|[:：=])\s*[^。；，）\n<]+",
    re.I,
)
_COMMAND = re.compile(
    r"(?:按|开启|打开|启动)(RECALL|SEND|STORE)(?:键|功能|通讯接口)", re.I
)
_CODE = re.compile(
    r"(?:故障码|故障代码|错误码|错误代码)\s*([a-z]{1,4}[-_.]?\d+[a-z]?)\s*[:：]", re.I
)
_PROCEDURE = re.compile(r"^(清洁|更换|安装|恢复|还原|设置|配置|验证|导出)(.+)$")
_STEP = re.compile(r"单击|点击|按下|取出|打开|执行|使用|关闭|拔下|页面向导")
_LINK_FEATURE = re.compile(
    r"(?:只支持|仅支持|可连接到)[^。；\n<]+|^\s*(?:display|show) [a-z0-9 _-]+$",
    re.I | re.M,
)
_FAULT_COLUMNS = {"问题", "故障", "故障码", "故障现象", "现象"}
_CAUSE_COLUMNS = {"原因", "可能原因", "故障原因"}
_ACTION_COLUMNS = {"操作", "解决方法", "解决方案", "排除方法", "处理方法", "对策"}
_SPECIFICATION_HEADERS = {"功能", "规格", "项目", "参数", "特性"}


@dataclass
class _Facts:
    """按切片收集边与实体，避免窗口里别处的事实被标成当前切片。"""

    chunk_id: str
    entities: dict[str, Entity] = field(default_factory=dict)
    edges: dict[tuple[str, str, str], Relation] = field(default_factory=dict)

    def add(
        self,
        source: Entity,
        relation: RelationType,
        target: Entity,
        quote: str,
        header_id: str = "",
    ) -> None:
        self.entities.update({source.entity_id: source, target.entity_id: target})
        key = (source.entity_id, relation.value, target.entity_id)
        extra = {"evidence": quote, "chunk_id": self.chunk_id}
        if header_id and header_id != self.chunk_id:
            extra["context_chunk_id"] = header_id
        self.edges.setdefault(key, Relation(*key, properties=extra))

    def result(self) -> ExtractionResult:
        ids = tuple(
            item
            for item in self.entities
            if len(item.encode()) <= CHUNK_ENTITY_ID_MAX_BYTES
        )
        return ExtractionResult(
            tuple(self.entities.values()),
            tuple(self.edges.values()),
            ids[:CHUNK_ENTITY_IDS_CAPACITY],
        )


class RuleEntityExtractor(BaseEntityExtractor):
    """通过可解释的手册规则抽取关系，遇到证据不足时安全返回空结果。"""

    def extract(self, chunk: Chunk) -> ExtractionResult:
        """从单块提取事实。跨块表格通过批量入口恢复。"""
        return self.extract_batch([chunk])[0]

    def extract_batch(self, chunks: list[Chunk]) -> list[ExtractionResult]:
        """归组相邻同章节切片。结果与输入等长、同序，类型保持不变。"""
        facts = [_Facts(chunk.chunk_id) for chunk in chunks]
        documents: dict[str, list[tuple[Chunk, _Facts]]] = defaultdict(list)
        for chunk, entry in zip(chunks, facts, strict=True):
            documents[chunk.metadata.doc_id].append((chunk, entry))
        for document in documents.values():
            document.sort(key=lambda item: item[0].metadata.chunk_index)
            products = _products(document[0][0])
            for _, sections in groupby(
                document, key=lambda item: item[0].metadata.heading_path
            ):
                section: list[tuple[Chunk, _Facts]] = []
                for chunk, entry in sections:
                    if (
                        section
                        and chunk.metadata.chunk_index
                        != section[-1][0].metadata.chunk_index + 1
                    ):
                        _extract_tables(section, products)
                        section = []
                    section.append((chunk, entry))
                    _extract_text(chunk, entry, products)
                _extract_tables(section, products)
        return [entry.result() for entry in facts]


def _entity(kind: EntityType, name: str, product: str | None = None) -> Entity:
    return Entity(build_entity_id(kind, name, product_model=product), kind.value, name)


def _products(chunk: Chunk) -> tuple[Entity, ...]:
    try:
        labels = json.loads(chunk.metadata.extra.get("product_models", "[]"))
    except ValueError:
        labels = []
    if isinstance(labels, list):
        entities = tuple(
            _entity(EntityType.PRODUCT, label)
            for label in labels
            if isinstance(label, str) and label.strip()
        )
        if entities:
            return entities
    model = discover_document_model(chunk.metadata.file_name, _body(chunk.text))
    return (_entity(EntityType.PRODUCT, model),) if model else ()


def _body(text: str) -> str:
    # 图注可能含视觉模型的推测，关系引用使用手册正文。
    return "\n".join(
        line
        for line in text.splitlines()
        if not line.lstrip().startswith(("![", "> 图片说明"))
    )


def _extract_text(chunk: Chunk, facts: _Facts, products: tuple[Entity, ...]) -> None:
    text = _body(chunk.text)
    title = re.sub(
        r"^[\d.]+\s+", "", chunk.metadata.heading_path.rsplit(" > ", 1)[-1]
    ).strip(" ：:")
    procedure = _PROCEDURE.fullmatch(title)
    step = next(
        (
            line
            for line in text.splitlines()
            if not line.startswith("#") and _STEP.search(line)
        ),
        "",
    )
    for product in products:
        for pattern in (_SPECIFICATION, _COMMAND, _LINK_FEATURE):
            for match in pattern.finditer(text):
                quote = match.group().strip()
                facts.add(
                    product,
                    RelationType.HAS_FEATURE,
                    _entity(
                        EntityType.FEATURE, match.group(1) if match.lastindex else quote
                    ),
                    quote,
                )
        for match in _CODE.finditer(text):
            facts.add(
                product,
                RelationType.HAS_FAULT,
                _entity(EntityType.FAULT, match.group(1), product.name),
                match.group(),
            )
        if procedure and step:
            facts.add(
                _entity(EntityType.SOLUTION, title),
                RelationType.APPLIES_TO,
                product,
                step,
            )
            action, part = procedure.groups()
            if action in {"清洁", "更换", "安装"} and part.strip() and part in step:
                facts.add(
                    product,
                    RelationType.HAS_COMPONENT,
                    _entity(EntityType.COMPONENT, part),
                    step,
                )


def _extract_tables(
    section: list[tuple[Chunk, _Facts]], products: tuple[Entity, ...]
) -> None:
    text = ""
    offsets = []
    inside = False
    for chunk, _ in section:
        if not inside and text:
            text += "\n"
        offsets.append(len(text))
        piece = _body(chunk.text)
        text += piece
        for tag in _TABLE_TAG.finditer(piece):
            inside = not tag.group().startswith("</")
    for table in _TABLE.finditer(text):
        rows = list(_rows(table.group(1), table.start(1)))
        if not rows:
            continue
        header, offset, _ = rows[0]
        header_id = section[bisect_right(offsets, offset) - 1][1].chunk_id
        for values, offset, quote in rows[1:]:
            if len(header) == len(values):
                entry = section[bisect_right(offsets, offset) - 1][1]
                _read_row(header, values, quote, entry, header_id, products)


def _rows(text: str, offset: int) -> list[tuple[tuple[str, ...], int, str]]:
    results = []
    pending: dict[int, tuple[int, str]] = {}
    for row in _ROW.finditer(text):
        values = {col: value for col, (_, value) in pending.items()}
        pending = {
            col: (count - 1, value)
            for col, (count, value) in pending.items()
            if count > 1
        }
        col = 0
        for cell in _CELL.finditer(row.group(1)):
            attrs, body = cell.groups()
            name = " ".join(unescape(_TAG.sub("", body)).split())
            span = re.search(r"\browspan\s*=\s*['\"]?([1-9]\d?)\b", attrs, re.I)
            colspan = re.search(r"\bcolspan\s*=\s*['\"]?([1-9]\d?)\b", attrs, re.I)
            for _ in range(int(colspan.group(1)) if colspan else 1):
                while col in values:
                    col += 1
                values[col] = name
                if span and int(span.group(1)) > 1:
                    pending[col] = (int(span.group(1)) - 1, name)
                col += 1
        if values:
            results.append(
                (
                    tuple(values.get(index, "") for index in range(max(values) + 1)),
                    offset + row.start(),
                    row.group(),
                )
            )
    return results


def _read_row(
    headers: tuple[str, ...],
    values: tuple[str, ...],
    quote: str,
    facts: _Facts,
    header_id: str,
    products: tuple[Entity, ...],
) -> None:
    columns = dict(zip(headers, values, strict=True))
    fault = next(
        (value.strip("。 ") for key, value in columns.items() if key in _FAULT_COLUMNS),
        "",
    )
    if fault and columns.keys() & (_CAUSE_COLUMNS | _ACTION_COLUMNS):
        for product in products:
            node = _entity(EntityType.FAULT, fault, product.name)
            facts.add(product, RelationType.HAS_FAULT, node, quote, header_id)
            for key, value in columns.items():
                phrase = value.split("。", 1)[0].strip(" —-")
                if phrase and key in _CAUSE_COLUMNS:
                    facts.add(
                        node,
                        RelationType.CAUSED_BY,
                        _entity(EntityType.CAUSE, phrase),
                        quote,
                        header_id,
                    )
                if phrase and key in _ACTION_COLUMNS:
                    facts.add(
                        node,
                        RelationType.SOLVED_BY,
                        _entity(EntityType.SOLUTION, phrase),
                        quote,
                        header_id,
                    )
    if headers[0] in _SPECIFICATION_HEADERS and values[0]:
        for column, value in zip(headers[1:], values[1:], strict=True):
            if value and model_candidates(column) == [column]:
                feature = _entity(EntityType.FEATURE, f"{values[0]} {value}")
                facts.add(
                    _entity(EntityType.PRODUCT, column),
                    RelationType.HAS_FEATURE,
                    feature,
                    quote,
                    header_id,
                )
