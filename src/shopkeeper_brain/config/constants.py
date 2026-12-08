"""全局常量。

职责：存放不随环境变化的数值与字段名。凡是可以按环境调整的值（路径、模型名、
      阈值）都属于配置，必须放 `config/settings.py`，不要放这里。

在分层中的位置：基础层 config/。

设计要点：
- 这些值是**模型或接口的固有属性**，改了就意味着换模型或改协议，
  因此不适合做成环境变量 —— 让它们可配置反而会制造「配错了也能启动」的隐患。
"""

# ── BGE-M3 模型维度 ──
# 稠密向量维度由模型结构决定（XLM-RoBERTa-large 的 hidden size）。
# 建 Milvus collection 时按此建字段，换模型必须重建 collection。
EMBEDDING_DIM = 1024

# 稀疏向量的词表大小。lexical weight 是一个稀疏字典，
# 最大 key 值加一即词表规模，Milvus 建 SPARSE_FLOAT_VECTOR 时用作维度上限。
SPARSE_VOCAB_SIZE = 250_002

# ── 检索默认参数 ──
# RRF 的 k 值取原论文经验值 60。k 越大，排名靠后的结果权重衰减越慢，
# 融合结果越接近「各路均摊」；k 越小，头部结果主导越明显。
DEFAULT_RRF_K = 60

# ── 文档标识 ──
# 切片 ID 格式：{doc_id}_c{index:04d}。固定 4 位宽度保证字典序与原始顺序一致。
CHUNK_ID_TEMPLATE = "{doc_id}_c{index:04d}"

# ── 字段名常量 ──
# 集中定义可避免「写入时叫 file_name、查询时写成 filename」这类低级错误，
# 这类错误在 Milvus 里表现为静默返回空结果，排查成本很高。
FIELD_CHUNK_ID = "chunk_id"
FIELD_DOC_ID = "doc_id"
FIELD_TEXT = "text"
FIELD_DENSE_VECTOR = "dense_vector"
FIELD_SPARSE_VECTOR = "sparse_vector"
FIELD_PAGE_NO = "page_no"
FIELD_PAGE_RANGE = "page_range"
FIELD_HEADING_PATH = "heading_path"
FIELD_SECTION_TYPE = "section_type"
FIELD_CHUNK_INDEX = "chunk_index"
FIELD_CHAR_COUNT = "char_count"
FIELD_TOKEN_COUNT = "token_count"
FIELD_PARENT_CHUNK_ID = "parent_chunk_id"
FIELD_CHUNK_LEVEL = "chunk_level"
FIELD_SUMMARY = "summary"
FIELD_KEYWORDS = "keywords"
FIELD_ENTITY_IDS = "entity_ids"
CHUNK_ENTITY_ID_MAX_BYTES = 128
CHUNK_ENTITY_IDS_CAPACITY = 64
FIELD_TENANT_ID = "tenant_id"
FIELD_IS_ACTIVE = "is_active"
FIELD_CREATED_AT = "created_at"
FIELD_EXTRA = "extra"

# 文档级字段冗余在切片行上的字段名，用于检索过滤与引用展示。
FIELD_FILE_NAME = "file_name"
FIELD_FILE_HASH = "file_hash"
FIELD_PRODUCT_MODELS = "product_models"
FIELD_BRAND = "brand"
FIELD_PRODUCT_LINE = "product_line"
FIELD_CATEGORY = "category"
FIELD_DOC_TYPE = "doc_type"
FIELD_LANGUAGE = "language"
FIELD_DOC_VERSION = "doc_version"
