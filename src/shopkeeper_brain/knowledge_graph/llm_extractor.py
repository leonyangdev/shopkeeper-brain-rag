"""基于大模型的实体关系抽取器。

职责：把连续切片聚合成抽取窗口，调用 LLM 按封闭 schema 输出实体与关系，
再经 `schema.build_extraction_result` 的证据闸门得到可信的 `ExtractionResult`。

在分层中的位置：能力层 knowledge_graph 的具体实现，实现 `BaseEntityExtractor`
契约。它只产生抽取结果，不写图数据库 —— 写图由 `persisting_extractor.py`
的包装器负责，这样「抽取」与「持久化」可以分别测试、分别替换。

设计要点：
- **为什么按 heading_path 聚合窗口而不是逐块抽取**：一个故障现象与它的
  原因、方案经常跨 2~4 个切片。逐块抽取只能看到半句话，模型会漏掉跨块
  关系；把同一小节连续切片合并到约 1500 字再送 LLM，既覆盖完整语义，
  又不会让单次请求超出上下文。
- **为什么要做确定性锚点**：LLM 可能漏掉型号或故障码，而这两类词恰恰是
  多跳查询的入口。型号从文件名确定性地取，故障码用带上下文的严格正则
  识别后直接写入结果，不依赖模型「记得写」。锚点绕过证据闸门 —— 它们
  来自元数据或正则，不是模型生成的，可能不出现在正文中。
- **为什么每个窗口只重试一次**：结构化输出失败通常是模型偶发的格式漂移，
  第二次仍失败说明提示词或 schema 与该模型不匹配，继续重试只会放大成本。
  单窗口失败返回空结果，不阻断整份文档的索引。
- **为什么 max_tokens 默认要远大于 JSON 本身**：思考型模型的 reasoning
  token 与正文共享同一份 max_tokens 预算。预算不足时服务端会返回空
  content（finish_reason=length），看起来像模型拒绝输出，实际只是被
  思考过程吃满。实测 1500 字窗口约需 3000+ token，因此默认留到 8192。
- **为什么缓存 key 含 schema 版本与模型名**：只按文本哈希缓存时，修改
  schema 或换模型后仍会命中旧结果，表现为「改了代码但抽取结果没变」，
  排查成本极高。把版本与模型名纳入 key，升级时自然失效。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from shopkeeper_brain.core.chunk import Chunk
from shopkeeper_brain.core.graph import Entity, ExtractionResult
from shopkeeper_brain.exceptions import ShopkeeperBrainError
from shopkeeper_brain.generation.base import BaseLLM, LLMMessage
from shopkeeper_brain.knowledge_graph.base import BaseEntityExtractor
from shopkeeper_brain.knowledge_graph.model_tokens import (
    discover_document_model,
    iter_fault_matches,
)
from shopkeeper_brain.knowledge_graph.schema import (
    SCHEMA_VERSION,
    EntityType,
    LLMExtraction,
    LLMRelation,
    build_entity_id,
    build_extraction_result,
    is_text_mentioned,
    schema_description,
)
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)

# 提示词版本。修改系统提示、输出格式或锚点规则时递增 —— 它和
# `SCHEMA_VERSION` 一起参与缓存 key，避免旧缓存掩盖新提示词的效果。
# v2：schema 新增 Feature / has_feature，提示词中的 schema 说明随之变化。
_PROMPT_VERSION = "2"

# 故障码上下文关键词。只有附近出现这些词时才锚定，避免把规格书里的
# `A4`、`USB3` 之类普通记号写成故障节点。
_FAULT_CONTEXT = re.compile(r"故障|错误|代码|报错|异常|指示灯|闪烁|报警")

# 锚点上下文半径。太短会漏掉「故障码：E4」这种前文关键词，
# 太长会把相邻段落的「故障」错误地算到无关记号头上。
_FAULT_CONTEXT_RADIUS = 30


@dataclass(frozen=True)
class _Window:
    """一个抽取窗口。

    Args:
        chunk_indices: 该窗口覆盖的切片下标，用于把窗口结果映射回切片。
        text: 送进 LLM 的原文（含小节标题），同时作为证据闸门的比对文本。
        heading_path: 小节标题路径，写入提示词帮助模型理解上下文。
        product_model: 该窗口所属型号，用于给故障码做作用域。
    """

    chunk_indices: tuple[int, ...]
    text: str
    heading_path: str
    product_model: str | None


class LLMEntityExtractor(BaseEntityExtractor):
    """调用 LLM 抽取实体与关系的抽取器。"""

    def __init__(
        self,
        llm: BaseLLM,
        *,
        window_chars: int = 1500,
        max_tokens: int = 2048,
        concurrency: int = 4,
        cache_dir: Path | None = None,
    ) -> None:
        """初始化。

        Args:
            llm: 大模型客户端。抽取使用低温度，答案生成用的是另一份配置。
            window_chars: 单个窗口的目标字符数。窗口按「不拆散小节」优先，
                因此实际长度可能略超该值。
            max_tokens: 单次抽取的输出上限。关系密集的小节容易超过 1024，
                配置为 2048 以减少 JSON 被截断后重试的概率。
            concurrency: 并发窗口数。线程池只用于 IO（LLM 请求），
                每个窗口的文本与结果互不共享，不存在竞态。
            cache_dir: 抽取缓存目录。None 表示不缓存；目录不可写时只告警。
        """
        self._llm = llm
        self._window_chars = window_chars
        self._max_tokens = max_tokens
        self._concurrency = max(1, concurrency)
        self._cache_dir = cache_dir

    def extract(self, chunk: Chunk) -> ExtractionResult:
        """抽取单个切片。

        单块无法组成跨块窗口，结果通常弱于 `extract_batch`。保留该实现
        是为了满足契约，真实索引链路应使用批量接口。
        """
        return self.extract_batch([chunk])[0]

    def extract_batch(self, chunks: list[Chunk]) -> list[ExtractionResult]:
        """批量抽取，返回与输入等长、顺序一致的结果。

        窗口内所有切片共享该窗口的实体与关系，但 `entity_ids` 按「该切片
        正文是否真的提到这个实体」过滤 —— 同一小节里讲安装的切片不应
        因为同节提到了故障码而被图谱召回命中。

        Args:
            chunks: 待抽取的切片，通常来自同一份文档。

        Returns:
            与 `chunks` 等长的结果列表。
        """
        results: list[ExtractionResult] = [ExtractionResult() for _ in chunks]
        # 文档级型号在窗口聚合前一次性确定：文件名优先，文件名无型号时
        # 从正文首屏发现（如「万用表的使用.pdf」的 RS-12 写在封面）。
        # 所有窗口共享同一作用域与型号锚点，避免产品节点只挂在提到型号的
        # 那一两个切片上，导致整篇文档无法被图谱召回。
        doc_model = discover_document_model(
            chunks[0].metadata.file_name if chunks else "",
            self._document_head_text(chunks),
        )
        windows = self._build_windows(chunks, doc_model=doc_model)
        if not windows:
            return results

        window_results = self._extract_windows(windows)
        for window, result in zip(windows, window_results, strict=True):
            for index in window.chunk_indices:
                chunk = chunks[index]
                # 锚点不参与「正文是否提到」的过滤：型号是整份文档的属性。
                # 若某节没有重复写型号就丢掉它，图谱召回会永远命中不到这一节，
                # 而这恰恰是多跳问题需要的段落。
                anchor_ids: tuple[str, ...] = ()
                if not result.is_empty:
                    anchor_ids = tuple(
                        entity.entity_id
                        for entity in self._anchor_entities(chunk.text, doc_model)
                    )
                results[index] = replace(
                    result,
                    entity_ids=_merge_ids(
                        anchor_ids,
                        self._entity_ids_for_chunk(chunk.text, result),
                    ),
                )
        return results

    def _extract_windows(self, windows: list[_Window]) -> list[ExtractionResult]:
        """并发执行窗口抽取并保持顺序。"""
        if len(windows) == 1 or self._concurrency <= 1:
            return [self._extract_window(window) for window in windows]

        workers = min(self._concurrency, len(windows))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(self._extract_window, windows))

    def _extract_window(self, window: _Window) -> ExtractionResult:
        """抽取一个窗口。

        失败只返回空结果并告警：单个小节格式漂移不应让整份文档索引失败，
        否则一份 200 页手册可能因为一页表格反复重跑。
        """
        cache_key = self._cache_key(window.text)
        raw = self._read_cache(cache_key)
        if raw is None:
            raw = self._call_llm(window)
            if raw is None:
                return ExtractionResult()
            self._write_cache(cache_key, raw)

        return build_extraction_result(
            raw,
            window_text=window.text,
            product_model=window.product_model,
            anchor_entities=self._anchor_entities(
                window.text,
                window.product_model,
            ),
        )

    def _call_llm(self, window: _Window) -> LLMExtraction | None:
        """调用一次 LLM，结构校验失败时重试一次。"""
        messages = [
            LLMMessage(role="system", content=_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    f"【小节】{window.heading_path or '无'}\n"
                    f"【产品型号】{window.product_model or '未知'}\n"
                    f"【原文】\n{window.text}"
                ),
            ),
        ]
        for attempt in range(2):
            try:
                raw_text = self._llm.chat(
                    messages,
                    temperature=0.0,
                    max_tokens=self._max_tokens,
                )
                return _parse_extraction(raw_text)
            except (ShopkeeperBrainError, ValueError) as error:
                logger.warning(
                    "窗口抽取失败，准备重试",
                    attempt=attempt + 1,
                    heading=window.heading_path,
                    error=str(error),
                )
        logger.warning("窗口抽取连续失败，返回空结果", heading=window.heading_path)
        return None

    def _build_windows(
        self, chunks: list[Chunk], *, doc_model: str | None = None
    ) -> list[_Window]:
        """按文档、小节与长度把切片聚合成窗口。

        切分顺序：文档变化 → 必拆；小节变化 → 必拆（跨小节的句子通常
        不再共享主语，强行合并会让关系错挂）；长度超限 → 拆。
        单块本身超过 `window_chars` 时独占一个窗口，不做二次切分 ——
        再切会破坏块内已经完整的句子。
        """
        windows: list[_Window] = []
        indices: list[int] = []
        parts: list[str] = []
        key: tuple[str, str] | None = None
        heading_path = ""
        product_model: str | None = None
        length = 0

        def flush() -> None:
            nonlocal indices, parts, length, key, heading_path, product_model
            if not indices:
                return
            body = "\n".join(parts)
            text = f"{heading_path}\n{body}" if heading_path else body
            windows.append(
                _Window(
                    chunk_indices=tuple(indices),
                    text=text,
                    heading_path=heading_path,
                    product_model=product_model,
                )
            )
            indices = []
            parts = []
            length = 0
            key = None

        for index, chunk in enumerate(chunks):
            text = _strip_urls(chunk.text.strip())
            if not text:
                continue
            chunk_key = (chunk.metadata.doc_id, chunk.metadata.heading_path)
            if indices and (
                chunk_key != key or length + len(text) > self._window_chars
            ):
                flush()
            if not indices:
                key = chunk_key
                heading_path = chunk.metadata.heading_path
                product_model = doc_model
            indices.append(index)
            parts.append(text)
            length += len(text)
        flush()
        return windows

    @staticmethod
    def _document_head_text(chunks: list[Chunk], max_chars: int = 2000) -> str:
        """截取文档开头若干字，用于发现封面/首页的型号。

        只看开头是有意为之：型号几乎总在封面或首页，限制范围可避免把
        规格参数里的数字（220V、1999）误判成型号。
        """
        parts: list[str] = []
        total = 0
        for chunk in chunks:
            piece = chunk.text.strip()
            if not piece:
                continue
            parts.append(piece)
            total += len(piece)
            if total >= max_chars:
                break
        text = "\n".join(parts)[:max_chars]
        # 图片 URL 里带 doc_id 与文件名（如 .../dda777da-8ba9-....jpg），
        # 会被型号正则误判成 Product 并锚定到整篇文档。发现型号只需要
        # 正文文字，先把 URL 去掉。
        return _strip_urls(text)

    def _anchor_entities(
        self,
        text: str,
        product_model: str | None,
    ) -> list[Entity]:
        """构造确定性锚点实体。

        型号锚点来自文件名；故障码锚点要求「有型号作用域 + 附近出现
        故障相关词」，两个条件同时满足才写入，避免把规格参数写成故障。
        """
        anchors: list[Entity] = []
        models = (product_model,) if product_model else ()
        for model in models:
            anchors.append(
                Entity(
                    entity_id=build_entity_id(EntityType.PRODUCT, model),
                    entity_type=EntityType.PRODUCT.value,
                    name=model,
                    properties={"anchor": "file_name"},
                )
            )

        if product_model is None:
            return anchors
        known_models = {model.casefold() for model in models}
        for code in _fault_codes_in_context(text):
            if code.casefold() in known_models:
                continue
            anchors.append(
                Entity(
                    entity_id=build_entity_id(
                        EntityType.FAULT,
                        code,
                        product_model=product_model,
                    ),
                    entity_type=EntityType.FAULT.value,
                    name=code,
                    properties={"anchor": "regex"},
                )
            )
        return anchors

    def _entity_ids_for_chunk(
        self,
        chunk_text: str,
        result: ExtractionResult,
    ) -> tuple[str, ...]:
        """筛出该切片正文真正提到的实体 ID。"""
        return tuple(
            entity.entity_id
            for entity in result.entities
            if is_text_mentioned(chunk_text, entity.name)
            or is_text_mentioned(chunk_text, entity.properties.get("mention", ""))
        )

    def _cache_key(self, text: str) -> str:
        """计算缓存 key。

        包含 schema 版本、提示词版本与模型名，任一变化都会让旧缓存失效。
        """
        payload = f"{SCHEMA_VERSION}|{_PROMPT_VERSION}|{self._llm.model_name}|{text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _read_cache(self, cache_key: str) -> LLMExtraction | None:
        """读取缓存。文件缺失、损坏或 schema 不兼容时视为未命中。"""
        if self._cache_dir is None:
            return None
        path = self._cache_dir / f"{cache_key}.json"
        if not path.is_file():
            return None
        try:
            payload: Any = json.loads(path.read_text(encoding="utf-8"))
            return LLMExtraction.model_validate(payload)
        except (OSError, ValueError, ValidationError) as error:
            logger.warning(
                "抽取缓存读取失败，将重新抽取", path=str(path), error=str(error)
            )
            return None

    def _write_cache(self, cache_key: str, extraction: LLMExtraction) -> None:
        """写入缓存。磁盘不可写只告警，不影响索引。"""
        if self._cache_dir is None:
            return
        path = self._cache_dir / f"{cache_key}.json"
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(extraction.model_dump_json(indent=2), encoding="utf-8")
        except OSError as error:
            logger.warning("抽取缓存写入失败", path=str(path), error=str(error))


def _strip_urls(text: str) -> str:
    """去掉 Markdown 图片/链接中的 URL。

    图片 URL 形如 `.../shopkeeper-images/{doc_id}/p001_i000.jpg`，里面
    同时含文档 ID 与图片文件名。模型会把它们当成产品型号或部件抽出来，
    写进图谱后表现为一堆无意义的 Product 节点；图片说明（`> 图片说明：`）
    才是有语义的内容，必须保留。
    """
    return re.sub(r"https?://\S+", " ", text)


def _parse_extraction(text: str) -> LLMExtraction:
    """从 LLM 返回文本解析结构化抽取结果。

    兼容三种常见形态：纯 JSON、```json 围栏、JSON 前后夹带解释文字。
    解析失败抛 `ValueError`，由调用方决定是否重试。

    Raises:
        ValueError: 找不到 JSON 对象或结构不符合 schema。
    """
    payload = _extract_json_object(text)
    try:
        return LLMExtraction.model_validate(payload)
    except ValidationError:
        # 关系类型标错（如把 Feature 当 Component）会让整份 JSON 校验失败。
        # 整窗丢弃代价太大 —— 同窗的实体与其余合法关系都还在。这里逐条
        # 校验关系，只丢掉标错的那几条；实体本身非法时仍抛错交给重试。
        entities = payload.get("entities") or []
        relations = [
            item
            for item in (payload.get("relations") or [])
            if _is_valid_relation(item)
        ]
        return LLMExtraction.model_validate(
            {"entities": entities, "relations": relations}
        )


def _is_valid_relation(item: object) -> bool:
    """单条关系是否符合 schema（含端点类型约束）。"""
    try:
        LLMRelation.model_validate(item)
    except ValidationError:
        return False
    return True


def _extract_json_object(text: str) -> dict[str, Any]:
    """截出文本中的第一个 JSON 对象。"""
    candidate = text.strip()
    if candidate.startswith("```"):
        # 去掉 ```json 与结尾的 ```，模型经常会无视「只输出 JSON」的约束。
        candidate = re.sub(r"^```[A-Za-z]*\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"LLM 输出中没有 JSON 对象：{text[:80]!r}")
    payload = json.loads(candidate[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError(f"LLM 输出的 JSON 不是对象：{type(payload).__name__}")
    return payload


def _merge_ids(*groups: tuple[str, ...]) -> tuple[str, ...]:
    """按出现顺序合并多组实体 ID 并去重。"""
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for entity_id in group:
            if entity_id and entity_id not in seen:
                seen.add(entity_id)
                merged.append(entity_id)
    return tuple(merged)


def _fault_codes_in_context(text: str) -> Iterable[str]:
    """找出附近出现故障关键词的故障码候选。"""
    for match in iter_fault_matches(text):
        code = match.group(1)
        start = max(0, match.start() - _FAULT_CONTEXT_RADIUS)
        end = min(len(text), match.end() + _FAULT_CONTEXT_RADIUS)
        if _FAULT_CONTEXT.search(text[start:end]):
            yield code


_SYSTEM_PROMPT = f"""你是设备售后手册的知识图谱抽取器。只输出 JSON，不要输出解释、Markdown 或代码围栏。

{schema_description()}

规则：
1. 只抽取原文明确写出的实体与关系；原文没有的信息一律不要补充。
2. 每个实体的 mention 必须逐字摘自原文，不得改写、缩写或翻译。
3. 每条关系的 evidence 必须逐字摘自原文，并且必须包含支撑该关系的那句话。
4. 关系方向必须严格遵守上面的定义，不得反向；不确定方向时不要输出该关系。
5. 实体 name 使用简短规范名称，不要带整句话或标点。
6. 故障码（如 E4、F.01）的 type 填 Fault；产品型号填 Product。
7. 没有可抽取内容时输出：{{"entities": [], "relations": []}}

输出格式示例：
{{
  "entities": [
    {{"type": "Product", "name": "G540", "mention": "G540"}},
    {{"type": "Fault", "name": "E4", "mention": "E4"}},
    {{"type": "Cause", "name": "排水泵堵塞", "mention": "排水泵堵塞"}}
  ],
  "relations": [
    {{"source": "G540", "source_type": "Product", "relation": "has_fault",
      "target": "E4", "target_type": "Fault", "evidence": "G540 出现 E4 时先检查排水泵",
      "confidence": 0.9}},
    {{"source": "E4", "source_type": "Fault", "relation": "caused_by",
      "target": "排水泵堵塞", "target_type": "Cause", "evidence": "E4 通常由排水泵堵塞引起",
      "confidence": 0.9}}
  ]
}}
"""
