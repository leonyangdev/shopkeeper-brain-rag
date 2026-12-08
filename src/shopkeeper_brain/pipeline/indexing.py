"""索引流水线。

职责：把目录/文件中的 PDF 解析、切片、向量化并写入 Milvus。

在分层中的位置：编排层 pipeline。依赖能力层抽象（解析器、切片器、嵌入器、
存储、实体抽取器），不直接依赖任何具体实现 —— 具体实现由 `scripts/ingest.py`
这一组合根装配并注入。

设计要点：
- **文档 ID 决定去重与合并**：`evaluation_source_doc_id` 的算法是
  「有文字层按内容分组、扫描件按字节分组」。同一份手册以多个型号名发布时
  内容相同 → 同一 doc_id → 合并为一条文档，但 `file_names` 与 `product_models`
  保留全部值。这不是可选优化，而是评测集 `expected_doc_ids` 成立的前提。
- **重复组只解析一份**：同组文件内容完全相同，重复解析纯属浪费；OCR 尤其昂贵。
  解析后把各文件名推断出的型号做并集，写入合并后的文档元数据。
- **内容哈希在解析后计算**：扫描件原始提取文本是空字符串，若此时算哈希，
  所有扫描件的 content_hash 都相同，增量检测会完全失效。必须等 OCR 完成后
  用最终文本计算。文档 ID 则相反，必须用原始提取文本 —— 它与评测集口径绑定，
  不能受 OCR 引擎差异影响。
- **重建语义是「先删后写」**：切片参数变化后 chunk 数量会变，只 upsert 会留下
  旧的尾部切片。先按 doc_id 物理删除再写入，保证幂等。软删除是另一个接口，
  两者语义不同，不能混用。
- **失败不中断整批**：45 份语料里某一份损坏不应让其余 44 份白跑。单份失败
  记录到报告并继续，最后统一输出。
"""

import json
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from shopkeeper_brain.chunking.base import BaseChunker
from shopkeeper_brain.core.chunk import Chunk
from shopkeeper_brain.core.document import DocumentMetadata, ParsedDocument
from shopkeeper_brain.core.enums import DocumentStatus, ParseStatus
from shopkeeper_brain.embedding.base import BaseEmbedder
from shopkeeper_brain.exceptions import ParsingError, ShopkeeperBrainError
from shopkeeper_brain.knowledge_graph.base import BaseEntityExtractor
from shopkeeper_brain.parsing.base import BaseDocumentParser, TextLayerReport
from shopkeeper_brain.parsing.metadata_extractor import (
    FileMetadata,
    extract_file_metadata,
)
from shopkeeper_brain.pipeline.image_enrichment import ImageEnricher
from shopkeeper_brain.pipeline.intermediate_dump import dump_json
from shopkeeper_brain.storage.base import BaseVectorStore, ChunkRecord
from shopkeeper_brain.utils.hashing import (
    content_hash as compute_content_hash,
)
from shopkeeper_brain.utils.hashing import (
    evaluation_source_doc_id,
    file_hash,
)
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DocumentSummary:
    """一份文档的索引结果摘要。

    Args:
        doc_id: 文档 ID。
        file_names: 合并后的全部文件名。
        product_models: 合并后的全部型号。
        parse_method: 实际解析方式。
        parse_status: 解析质量状态。
        page_count: 页数。
        char_count: 有效字符数。
        chunk_count: 写入的切片数。
        merged_files: 该文档由几份文件合并而来。
    """

    doc_id: str
    file_names: tuple[str, ...]
    product_models: tuple[str, ...]
    parse_method: str
    parse_status: str
    page_count: int
    char_count: int
    chunk_count: int
    merged_files: int


@dataclass(frozen=True)
class IndexingReport:
    """一次索引运行的汇总。

    Args:
        documents: 成功索引的文档摘要。
        skipped: `(文件名, 原因)` 列表。
        failed: `(文件名, 错误)` 列表。
        total_chunks: 写入的切片总数。
        duration_seconds: 耗时。
        dry_run: 是否为试运行（未写向量库）。
    """

    documents: tuple[DocumentSummary, ...]
    skipped: tuple[tuple[str, str], ...]
    failed: tuple[tuple[str, str], ...]
    total_chunks: int
    duration_seconds: float
    dry_run: bool

    @property
    def indexed_files(self) -> int:
        """成功索引的文件数（合并组按组内文件数计）。"""
        return sum(summary.merged_files for summary in self.documents)


@dataclass(frozen=True)
class _FileCandidate:
    """待索引的单份文件及其指纹。"""

    path: Path
    file_hash: str
    file_size: int
    doc_id: str
    report: TextLayerReport
    metadata: FileMetadata


def merge_file_metadata(items: list[FileMetadata]) -> FileMetadata:
    """合并同组文件的元数据。

    规则：
    - 型号取并集并保持出现顺序 —— 这是「G540 / S520 Gen2 / S540 共用一份内容」
      能被分别检索到的关键。
    - 版本号去重后用 `|` 连接 —— 同一内容可能标注了不同平台版本。
    - 其余标量字段取第一个非空值。若同组文件品牌冲突，说明分组本身有问题，
      但分组依据是内容哈希，冲突概率极低，因此不做额外校验。

    Args:
        items: 同组文件各自的元数据。

    Returns:
        合并后的元数据。
    """
    models: list[str] = []
    versions: list[str] = []
    for item in items:
        for model in item.product_models:
            if model not in models:
                models.append(model)
        if item.doc_version and item.doc_version not in versions:
            versions.append(item.doc_version)

    def first_non_empty(field_name: str, default: str = "") -> str:
        for item in items:
            value = getattr(item, field_name)
            if value:
                return str(value)
        return default

    return FileMetadata(
        brand=first_non_empty("brand"),
        product_line=first_non_empty("product_line"),
        product_models=tuple(models),
        category=first_non_empty("category"),
        doc_type=first_non_empty("doc_type", "user_manual"),
        language=first_non_empty("language", "zh-cn"),
        doc_version="|".join(versions),
    )


class IndexingPipeline:
    """索引流水线。"""

    def __init__(
        self,
        parser: BaseDocumentParser,
        chunker: BaseChunker,
        embedder: BaseEmbedder,
        store: BaseVectorStore,
        entity_extractor: BaseEntityExtractor,
        *,
        tenant_id: str = "default",
        skip_scanned: bool = False,
        dry_run: bool = False,
        intermediate_dump_dir: Path | None = None,
        image_enricher: ImageEnricher | None = None,
    ) -> None:
        """初始化。

        Args:
            parser: 文档解析策略。
            chunker: 切片器。
            embedder: 向量化器。
            store: 向量存储。
            entity_extractor: 实体抽取器。阶段 1 为空实现，阶段 5 替换实现即可。
            tenant_id: 租户 ID。阶段 1 恒为 default。
            skip_scanned: 是否跳过扫描件（不执行 OCR）。
            dry_run: 为 True 时只解析与切片，不加载模型、不写向量库。
            intermediate_dump_dir: 各阶段中间产物的输出根目录。为 None 时不导出。
                仅供调试与学习，不参与索引结果。
            image_enricher: 图片增强器。为 None 时保留 MinerU 原始图片引用；
                启用后会生成描述、上传 MinIO 并回写 Markdown。
        """
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder
        self._store = store
        self._entity_extractor = entity_extractor
        self._tenant_id = tenant_id
        self._skip_scanned = skip_scanned
        self._dry_run = dry_run
        self._intermediate_dump_dir = intermediate_dump_dir
        self._image_enricher = image_enricher

    def index_path(
        self,
        path: Path,
        *,
        recreate: bool = False,
        max_files: int | None = None,
    ) -> IndexingReport:
        """索引一个文件或目录。

        Args:
            path: PDF 文件或包含 PDF 的目录。
            recreate: 是否重建 collection。为 True 会清空全部已有数据。
            max_files: 最多处理多少个文件。用于冒烟测试，省略时不限制。

        Returns:
            索引报告。

        Raises:
            FileNotFoundError: 路径不存在或目录中没有 PDF。
        """
        started = time.perf_counter()
        pdf_paths = self._discover(path)
        if max_files is not None:
            pdf_paths = pdf_paths[:max_files]
        if not pdf_paths:
            raise FileNotFoundError(f"路径下没有 PDF 文件：{path}")

        if not self._dry_run:
            self._store.ensure_collection(recreate=recreate)

        skipped: list[tuple[str, str]] = []
        failed: list[tuple[str, str]] = []
        summaries: list[DocumentSummary] = []
        total_chunks = 0

        for group in self._group_by_document(pdf_paths, skipped):
            try:
                summary = self._index_group(group)
            except (ParsingError, ShopkeeperBrainError, OSError) as error:
                names = ",".join(candidate.path.name for candidate in group)
                logger.error("文档索引失败", files=names, error=str(error))
                failed.append((names, str(error)))
                continue

            if summary is None:
                names = ",".join(candidate.path.name for candidate in group)
                skipped.append((names, "解析后没有有效文本"))
                continue

            summaries.append(summary)
            total_chunks += summary.chunk_count

        if not self._dry_run:
            self._store.flush()

        duration = time.perf_counter() - started
        report = IndexingReport(
            documents=tuple(summaries),
            skipped=tuple(skipped),
            failed=tuple(failed),
            total_chunks=total_chunks,
            duration_seconds=duration,
            dry_run=self._dry_run,
        )
        logger.info(
            "索引完成",
            documents=len(report.documents),
            files=report.indexed_files,
            chunks=report.total_chunks,
            skipped=len(report.skipped),
            failed=len(report.failed),
            seconds=round(duration, 1),
        )
        return report

    @staticmethod
    def _discover(path: Path) -> list[Path]:
        """收集待索引的 PDF。

        Args:
            path: 文件或目录。

        Returns:
            按文件名排序的 PDF 路径，保证每次运行顺序一致（分段与日志可比）。
        """
        if path.is_file():
            return [path] if path.suffix.lower() == ".pdf" else []
        if not path.is_dir():
            raise FileNotFoundError(f"路径不存在：{path}")
        return sorted(path.glob("*.pdf"))

    def _group_by_document(
        self,
        pdf_paths: list[Path],
        skipped: list[tuple[str, str]],
    ) -> list[list[_FileCandidate]]:
        """探测文字层并计算 doc_id，按 doc_id 分组。

        Args:
            pdf_paths: 待索引文件。
            skipped: 跳过记录收集器。探测阶段就失败的扫描件会写入这里。

        Returns:
            按首次出现顺序排列的文件分组。
        """
        groups: OrderedDict[str, list[_FileCandidate]] = OrderedDict()
        for pdf_path in pdf_paths:
            try:
                report = self._parser.inspect(pdf_path)
                if self._skip_scanned and not report.has_text_layer:
                    skipped.append((pdf_path.name, "扫描件（已禁用 OCR）"))
                    continue
                pdf_bytes = pdf_path.read_bytes()
                doc_id = evaluation_source_doc_id(pdf_bytes, report.page_texts)
                candidate = _FileCandidate(
                    path=pdf_path,
                    file_hash=file_hash(pdf_bytes),
                    file_size=len(pdf_bytes),
                    doc_id=doc_id,
                    report=report,
                    metadata=extract_file_metadata(pdf_path.name),
                )
            except (ParsingError, OSError) as error:
                logger.error("文件探测失败", file=pdf_path.name, error=str(error))
                skipped.append((pdf_path.name, f"探测失败：{error}"))
                continue
            groups.setdefault(doc_id, []).append(candidate)
        return list(groups.values())

    def _index_group(self, group: list[_FileCandidate]) -> DocumentSummary | None:
        """索引一个文档组（可能包含多份内容相同的文件）。

        Args:
            group: 同 doc_id 的文件列表。

        Returns:
            文档摘要；解析后无有效文本时返回 None。
        """
        # 同组内容完全相同，只解析排序后的第一份。排序保证结果可复现。
        ordered = sorted(group, key=lambda candidate: candidate.path.name)
        representative = ordered[0]
        logger.info(
            "解析文档",
            files=[candidate.path.name for candidate in ordered],
            doc_id=representative.doc_id,
            has_text_layer=representative.report.has_text_layer,
        )
        dump_dir = self._dump_directory(representative)
        self._dump_stage(
            dump_dir,
            "01_group.json",
            {
                "doc_id": representative.doc_id,
                "representative": representative.path.name,
                "file_count": len(ordered),
                "files": [
                    {
                        "file_name": candidate.path.name,
                        "file_hash": candidate.file_hash,
                        "file_size": candidate.file_size,
                        "has_text_layer": candidate.report.has_text_layer,
                        "page_count": candidate.report.page_count,
                        "char_count": candidate.report.char_count,
                        "empty_page_numbers": candidate.report.empty_page_numbers,
                        "metadata": candidate.metadata,
                    }
                    for candidate in ordered
                ],
            },
        )
        parsed = self._parser.parse(
            representative.path,
            report=representative.report,
        )
        self._dump_stage(
            dump_dir,
            "02_parsed.json",
            {
                "file_name": parsed.file_name,
                "file_hash": parsed.file_hash,
                "parse_method": parsed.parse_method,
                "parse_status": parsed.parse_status,
                "page_count": parsed.page_count,
                "char_count": parsed.char_count,
                "page_offsets": parsed.page_offsets,
                "pages": parsed.pages,
                "images": parsed.images,
                "markdown": parsed.markdown,
            },
        )
        if parsed.char_count == 0 or not parsed.markdown.strip():
            logger.warning(
                "解析结果为空，跳过写入",
                file=representative.path.name,
                method=str(parsed.parse_method),
            )
            return None

        metadata = self._build_document_metadata(ordered, parsed)
        self._dump_stage(dump_dir, "03_metadata.json", metadata)

        if self._image_enricher is not None and parsed.images:
            # 图片描述写进正文后字符长度会变，enricher 会同步修正 page_offsets；
            # 这一步必须在切片之前完成，否则 chunk 的页码会整体偏移。
            parsed, image_stats = self._image_enricher.enrich(
                parsed,
                doc_id=metadata.doc_id,
            )
            metadata = replace(
                metadata,
                extra={
                    **metadata.extra,
                    "images_total": str(image_stats.total),
                    "images_described": str(image_stats.described),
                    "images_skipped": str(image_stats.skipped),
                    "images_failed": str(image_stats.failed),
                },
            )
            self._dump_stage(
                dump_dir,
                "03b_image_enrichment.json",
                {
                    "stats": image_stats,
                    "page_offsets": parsed.page_offsets,
                    "markdown": parsed.markdown,
                },
            )

        chunks = self._chunker.chunk(parsed, metadata)
        self._dump_stage(dump_dir, "04_chunks.json", self._chunk_snapshot(chunks))
        if not chunks:
            return None

        # 实体抽取在切片之后、写库之前。阶段 1 的 NullEntityExtractor 返回
        # 等长空结果，entity_ids 写空元组；阶段 5 换成真实实现时，
        # 这段代码与存储 schema 都不需要改。
        # 让图谱复用去重后已确认的全部型号，避免只按代表文件名猜一个型号。
        models = json.dumps(metadata.product_models, ensure_ascii=False)
        extractions = self._entity_extractor.extract_batch(
            [
                replace(
                    chunk,
                    metadata=replace(
                        chunk.metadata,
                        extra={**chunk.metadata.extra, "product_models": models},
                    ),
                )
                for chunk in chunks
            ]
        )
        self._dump_stage(
            dump_dir,
            "05_extractions.json",
            [
                {"chunk_id": chunk.chunk_id, "result": extraction}
                for chunk, extraction in zip(chunks, extractions, strict=True)
            ],
        )
        chunks = [
            replace(
                chunk,
                metadata=replace(chunk.metadata, entity_ids=extraction.entity_ids),
            )
            for chunk, extraction in zip(chunks, extractions, strict=True)
        ]
        self._dump_stage(
            dump_dir, "06_chunks_with_entities.json", self._chunk_snapshot(chunks)
        )

        if self._dry_run:
            self._dump_stage(
                dump_dir,
                "07_dry_run.json",
                {
                    "doc_id": metadata.doc_id,
                    "chunk_count": len(chunks),
                    "note": "dry_run 未执行向量化与写入",
                },
            )
            logger.info(
                "试运行：跳过向量化与写入",
                doc_id=metadata.doc_id,
                chunks=len(chunks),
            )
            return self._summarize(metadata, parsed, len(chunks), len(ordered))

        # 阶段 3 起索引同时写入稀疏向量：稀疏召回与稠密召回共用一次前向，
        # 不需要额外的 BM25 组件。若这里仍写空稀疏向量，稀疏检索会永远
        # 命中不了任何切片，且不会报错 —— 属于最难排查的一类静默故障。
        embedding = self._embedder.embed_documents(
            [chunk.text for chunk in chunks],
            with_sparse=True,
        )
        if embedding.sparse_vectors is None:
            raise ShopkeeperBrainError("嵌入器未返回稀疏向量，无法完成阶段 3 索引")
        records = [
            ChunkRecord(
                chunk=chunk,
                document=metadata,
                dense_vector=dense,
                sparse_vector=sparse,
            )
            for chunk, dense, sparse in zip(
                chunks,
                embedding.dense_vectors,
                embedding.sparse_vectors,
                strict=True,
            )
        ]
        self._dump_stage(
            dump_dir,
            "07_embedding.json",
            {
                "doc_id": metadata.doc_id,
                "chunk_count": len(records),
                "dimension": self._embedder.dimension,
                "sparse_terms_total": sum(
                    len(record.sparse_vector or {}) for record in records
                ),
                # 只保留第一条完整向量，便于人工核对数值
                "first_vector": {
                    "chunk_id": records[0].chunk.chunk_id,
                    "values": list(records[0].dense_vector),
                },
                "vectors": [
                    {
                        "chunk_id": record.chunk.chunk_id,
                        "dimension": len(record.dense_vector),
                        "l2_norm": round(
                            sum(value * value for value in record.dense_vector) ** 0.5,
                            6,
                        ),
                        # 保存完整 1024 维向量。数据量太大，我们先注释！
                        # "values": list(record.dense_vector),
                    }
                    for record in records
                ],
            },
        )
        # 先删后写：切片参数变化会产生新的 chunk 数量，不清掉旧尾部会留下孤儿。
        self._store.delete_by_document(metadata.doc_id)
        self._store.upsert(records)
        self._dump_stage(
            dump_dir,
            "08_write.json",
            {
                "doc_id": metadata.doc_id,
                "chunk_count": len(records),
                "chunk_ids": [record.chunk.chunk_id for record in records],
                "models": metadata.product_models,
                "parse_method": parsed.parse_method,
                "parse_status": parsed.parse_status,
            },
        )
        logger.info(
            "文档已写入",
            doc_id=metadata.doc_id,
            files=len(ordered),
            chunks=len(records),
            models=list(metadata.product_models),
            method=str(parsed.parse_method),
        )
        return self._summarize(metadata, parsed, len(records), len(ordered))

    def _dump_directory(self, representative: _FileCandidate) -> Path | None:
        """计算当前文档的中间产物目录。

        Args:
            representative: 该文档组的代表文件。

        Returns:
            目录路径；未启用中间产物导出时返回 None。

        目录名带文档 ID 前 12 位与代表文件名，既避免不同文档互相覆盖，
        又方便在文件管理器里按手册名定位。
        """
        if self._intermediate_dump_dir is None:
            return None
        safe_stem = "".join(
            char if char.isalnum() or char in "-_." else "_"
            for char in representative.path.stem
        ).strip("._")[:60]
        return self._intermediate_dump_dir / (
            f"{representative.doc_id[:12]}_{safe_stem or 'document'}"
        )

    @staticmethod
    def _dump_stage(directory: Path | None, file_name: str, payload: object) -> None:
        """写一个阶段的中间产物。

        导出失败只告警：调试产物不应让整批索引失败，真正的存储错误由
        `BaseVectorStore` 的实现负责抛出。
        """
        if directory is None:
            return
        try:
            dump_json(directory / file_name, payload)
        except (OSError, TypeError, ValueError) as error:
            logger.warning(
                "中间产物写入失败",
                path=str(directory / file_name),
                error=str(error),
            )

    @staticmethod
    def _chunk_snapshot(chunks: list[Chunk]) -> list[dict[str, object]]:
        """把切片整理成便于阅读的调试结构。

        `Chunk` 的 `chunk_id` 是 property，直接 `asdict` 不会带出来；这里
        显式放到顶层，避免查看 JSON 时必须逐层展开 metadata。
        """
        return [
            {
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.metadata.chunk_index,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ]

    def _build_document_metadata(
        self,
        group: list[_FileCandidate],
        parsed: ParsedDocument,
    ) -> DocumentMetadata:
        """构造合并后的文档元数据。

        Args:
            group: 同 doc_id 的文件组。
            parsed: 代表文件的解析产物。

        Returns:
            文档元数据。
        """
        merged = merge_file_metadata([candidate.metadata for candidate in group])
        now = datetime.now(UTC)
        file_names = tuple(sorted({candidate.path.name for candidate in group}))
        # content_hash 用解析后的最终文本计算（扫描件即 OCR 文本）。
        digest = compute_content_hash([page.text for page in parsed.pages])
        if parsed.parse_status is ParseStatus.FAILED:
            status = DocumentStatus.ARCHIVED
        else:
            status = DocumentStatus.ACTIVE

        return DocumentMetadata(
            doc_id=group[0].doc_id,
            # 合并组的主 file_hash 取排序后的第一份，保证稳定；
            # 全部哈希放进 extra，增量检测时可按文件粒度比对。
            file_hash=min(candidate.file_hash for candidate in group),
            content_hash=digest,
            file_names=file_names,
            file_size=sum(candidate.file_size for candidate in group),
            mime_type="application/pdf",
            brand=merged.brand,
            product_line=merged.product_line,
            product_models=merged.product_models,
            category=merged.category,
            doc_type=merged.doc_type,
            language=merged.language,
            doc_version=merged.doc_version,
            tenant_id=self._tenant_id,
            status=status,
            created_at=now,
            updated_at=now,
            ingested_at=now,
            parse_status=parsed.parse_status,
            parse_method=parsed.parse_method,
            page_count=parsed.page_count,
            char_count=parsed.char_count,
            extra={
                "file_hashes": ",".join(
                    sorted(candidate.file_hash for candidate in group)
                ),
                "merged_files": str(len(group)),
            },
        )

    @staticmethod
    def _summarize(
        metadata: DocumentMetadata,
        parsed: ParsedDocument,
        chunk_count: int,
        merged_files: int,
    ) -> DocumentSummary:
        """构造文档摘要。"""
        return DocumentSummary(
            doc_id=metadata.doc_id,
            file_names=metadata.file_names,
            product_models=metadata.product_models,
            parse_method=str(parsed.parse_method),
            parse_status=str(parsed.parse_status),
            page_count=parsed.page_count,
            char_count=parsed.char_count,
            chunk_count=chunk_count,
            merged_files=merged_files,
        )
