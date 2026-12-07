"""实体抽取的持久化包装器。

职责：把「抽取」与「写图」组合成一个抽取器，使索引流水线无需知道
知识图谱是否需要写入，也无需在流水线里新增任何图谱相关分支。

在分层中的位置：能力层 knowledge_graph。它同时依赖两个抽象 ——
`BaseEntityExtractor` 与 `BaseGraphStore`，由工厂装配。

设计要点：
- **为什么写图副作用要放在包装器，而不是流水线**：阶段 5 的验收要求
  `pipeline/` 零修改。流水线只认「抽取器」，包装器在 `extract_batch`
  内部完成删除与写入，调用方看到的仍是「输入切片、输出抽取结果」。
- **为什么先抽取、后删除**：抽取会调用 LLM，是最容易失败的一步。
  若先按文档删除旧关系再抽取，一次 API 超时就会把该文档已有图谱清空。
  先拿到结果再删除，失败时旧图谱保持不变。
- **为什么按文档删除而不是全量清空**：索引是按文档增量进行的，
  全量清空会让其它未重跑文档的图谱数据一起消失。
- **为什么关系要写入 doc_id**：`delete_by_document` 依赖它做归属删除。
  同一三元组被多份文档支持时，doc_id 只能记录最后一个写入者 ——
  这是当前实现的已知简化：删除某份文档可能连带删除另一份文档也在
  支持的关系，重新索引后即可恢复。要彻底解决需要把关系属性扩展成
  `doc_ids` 列表，会改变 `Relation.properties` 的类型，超出阶段 5 范围。
"""

from __future__ import annotations

from dataclasses import replace

from shopkeeper_brain.core.chunk import Chunk
from shopkeeper_brain.core.graph import Entity, ExtractionResult, Relation
from shopkeeper_brain.knowledge_graph.base import BaseEntityExtractor
from shopkeeper_brain.storage.graph_base import BaseGraphStore
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class PersistingEntityExtractor(BaseEntityExtractor):
    """抽取并写入知识图谱的包装器。"""

    def __init__(
        self,
        extractor: BaseEntityExtractor,
        graph_store: BaseGraphStore,
    ) -> None:
        """初始化。

        Args:
            extractor: 真实抽取器，例如 `LLMEntityExtractor`。
            graph_store: 图存储。写入失败会向上抛出，由索引流水线按
                「单文档失败」处理 —— 显式失败优于静默产出半张图。
        """
        self._extractor = extractor
        self._graph_store = graph_store

    def extract(self, chunk: Chunk) -> ExtractionResult:
        """抽取单个切片并写入图谱。

        单块调用无法判断「这份文档是否正在全量重建」，因此这里**不删除**
        旧关系，只做增量写入。全量重建必须走 `extract_batch`，
        否则会误删同一文档其它切片贡献的关系。
        """
        result = self._extractor.extract(chunk)
        self._write(chunk.metadata.doc_id, [result], delete_existing=False)
        return result

    def extract_batch(self, chunks: list[Chunk]) -> list[ExtractionResult]:
        """批量抽取并按文档重建图谱关系。

        Args:
            chunks: 同一批待索引切片，通常来自同一份文档。

        Returns:
            与输入等长的抽取结果，写图不改变返回值。

        Raises:
            StorageError: 图数据库删除或写入失败。
        """
        results = self._extractor.extract_batch(chunks)

        grouped: dict[str, list[ExtractionResult]] = {}
        for chunk, result in zip(chunks, results, strict=True):
            grouped.setdefault(chunk.metadata.doc_id, []).append(result)

        for doc_id, doc_results in grouped.items():
            self._write(doc_id, doc_results, delete_existing=True)
        return results

    def _write(
        self,
        doc_id: str,
        results: list[ExtractionResult],
        *,
        delete_existing: bool,
    ) -> None:
        """把一个文档的抽取结果写入图数据库。

        Args:
            doc_id: 文档 ID，写入关系的归属属性。
            results: 该文档的全部抽取结果。
            delete_existing: 是否先删除该文档的旧关系。
        """
        entities = _deduplicate_entities(results)
        relations = _deduplicate_relations(results, doc_id=doc_id)
        if not entities and not relations:
            # 抽取不到内容时仍要清掉旧关系：这份文档可能只是内容变了，
            # 新版本没有可抽取的信息，留着旧关系会让图谱与正文脱节。
            if delete_existing:
                self._graph_store.delete_by_document(doc_id)
            return

        if delete_existing:
            self._graph_store.delete_by_document(doc_id)
        self._graph_store.upsert_entities(entities)
        self._graph_store.upsert_relations(relations)
        logger.debug(
            "图谱写入完成",
            doc_id=doc_id,
            entities=len(entities),
            relations=len(relations),
        )


def _deduplicate_entities(results: list[ExtractionResult]) -> list[Entity]:
    """按 entity_id 去重。

    同一窗口的实体与关系会随窗口内每个切片一起返回（便于单块调试），
    写图前必须去重，否则同一份文档会重复提交几十次相同节点。
    """
    seen: dict[str, Entity] = {}
    for result in results:
        for entity in result.entities:
            seen.setdefault(entity.entity_id, entity)
    return list(seen.values())


def _deduplicate_relations(
    results: list[ExtractionResult],
    *,
    doc_id: str,
) -> list[Relation]:
    """按三元组去重并写入文档归属。

    同一三元组出现多次时保留置信度最高的一条；doc_id 用于
    `delete_by_document` 的归属删除。
    """
    seen: dict[tuple[str, str, str], Relation] = {}
    for result in results:
        for relation in result.relations:
            key = (relation.source_id, relation.relation_type, relation.target_id)
            existing = seen.get(key)
            if existing is not None and existing.confidence >= relation.confidence:
                continue
            seen[key] = replace(
                relation,
                properties={**relation.properties, "doc_id": doc_id},
            )
    return list(seen.values())
