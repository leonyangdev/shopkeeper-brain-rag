"""领域枚举定义。

职责：集中定义跨模块共享的枚举值，避免各能力层自己定义一套字符串常量
      导致写入 Milvus 的值与读取时判断的值不一致。

在分层中的位置：领域层 core/。不依赖任何业务模块。

设计要点：
- 全部继承 `StrEnum`，`str(成员)` 直接得到枚举值本身，因此在 JSON 序列化、
  f-string 拼日志、写入 Milvus 标量字段时都不需要额外取 `.value`。
  若用普通 Enum，`str()` 会得到 `RecallSource.DENSE` 这样的结果，
  写进向量库后就再也查不出来了。
- `RecallSource.GRAPH` 在阶段 1 就定义好，阶段 5 才使用。提前定义的原因：
  召回来源会被写进评测报告与前端展示，枚举值一旦发布就不好改。
"""

from enum import StrEnum


class RecallSource(StrEnum):
    """召回来源。

    多路召回时用它标记某条结果来自哪一路，用于融合去重、评测拆解与前端展示。
    """

    DENSE = "dense"
    SPARSE = "sparse"
    # 预留：阶段 5 接入 Neo4j 后启用。阶段 1~4 该值不会被产生，
    # 但 RRF 的权重表已按三路配置，避免后期改数据结构。
    GRAPH = "graph"


class ParseMethod(StrEnum):
    """文档解析方式。

    记录到文档元数据中，用于事后判断「这条数据是怎么来的」——
    当检索效果异常时，先看解析方式往往能定位到 OCR 质量问题。
    """

    PYMUPDF = "pymupdf"
    MINERU = "mineru"
    RAPIDOCR = "rapidocr"
    MARKDOWN = "markdown"


class ParseStatus(StrEnum):
    """解析结果状态。"""

    SUCCESS = "success"
    # 部分成功：如少数页失败或 OCR 质量差，仍入库但标记出来
    PARTIAL = "partial"
    FAILED = "failed"


class DocumentStatus(StrEnum):
    """文档生命周期状态。

    用状态而非物理删除，是为了保留溯源能力：已归档文档仍能解释历史答案的来源。
    """

    ACTIVE = "active"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


class Visibility(StrEnum):
    """文档可见性。

    阶段 1~4 恒为 INTERNAL，仅作预留。企业级项目后期补权限过滤时，
    若没有这个字段就要重建 collection 并重灌全部数据。
    """

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"


class SectionType(StrEnum):
    """切片所属的版面元素类型。

    表格与图片标题需要区别对待：表格切片适合整表返回，图片标题需要带上图注，
    而正文切片按段落切分即可。预留此字段便于阶段 5 做分类型策略。
    """

    BODY = "body"
    TABLE = "table"
    FIGURE_CAPTION = "figure_caption"
    WARNING = "warning"


class ChunkLevel(StrEnum):
    """父块 / 子块层级。

    Small-to-Big 检索策略中，用小块做向量匹配（精准），返回大块给 LLM（完整）。
    """

    SMALL = "small"
    BIG = "big"


class AnswerStatus(StrEnum):
    """答案状态。

    显式区分「回答」与「拒答」，让拒答率可以被程序直接统计，
    而不是靠人工看输出文本判断。
    """

    ANSWERED = "answered"
    REFUSED = "refused"
