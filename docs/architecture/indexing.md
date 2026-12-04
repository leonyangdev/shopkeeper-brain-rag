# Indexing Pipeline（阶段 1）

写路径负责把 `data/raw/` 里的 PDF 变成 Milvus 中可检索的切片。阶段 1 完整落地了
这条链路，并保留了阶段 3~5 需要的稀疏向量、实体、父子块字段。

## 数据流

```text
PDF
 ├─ 文字层探测 ── 有文字 ──→ PyMuPDF 解析（字号/加粗识别标题）
 │                    └──→ 文字层为空时兜底 OCR
 └─ 无文字层 ─────────────→ RapidOCR / MinerU 解析
                                     │
                        ParsedDocument（Markdown + 逐页文本 + 页偏移）
                                     │
                    按文档 ID 分组合并（型号取并集）
                                     │
                        递归切分（标题感知 + 重叠）
                                     │
                        BGE-M3 稠密向量（阶段 3 加稀疏）
                                     │
                           Milvus upsert + flush
```

### 为什么先探测文字层

扫描件用 PyMuPDF 提取会得到空字符串。若不探测就解析，空文档会静默流入切片，
产生 0 个 chunk 或一段空白向量。探测使用「各页去空白后的总字符数 < 100」这一
阈值，与文档 ID 算法共用同一个常量，避免两处口径漂移。

### 两条解析路径的共同契约

两条路径都产出 `ParsedDocument`：Markdown 正文、逐页文本、每页在 Markdown 中的
起始偏移。切分层只认这个结构，不知道 PyMuPDF 或 OCR 的存在。

- 标题识别：编号（`3.2` / `第三章` / `一、`）优先，字号与加粗作为补充信号。
- 页码映射：切分后按 chunk 起始偏移二分查找页偏移表，不在正文里插入页分隔符。

### OCR 引擎选择

| 引擎 | 状态 | 适用场景 |
|---|---|---|
| RapidOCR（默认可用） | 随依赖安装，CPU 可跑 | 阶段 1 的 8 份扫描件，追求稳定与低依赖 |
| MinerU（可选） | 需单独安装 `mineru` 命令 | 表格结构还原，阶段 2 评测 `table_figure` 时再启用 |

配置 `OCR_ENGINE=mineru` 但本机未安装时，工厂会 warning 并回退 RapidOCR，
解析产物里记录的仍是实际使用的引擎。

识别结果按「文件哈希 + 引擎 + DPI」缓存到 `data/parsed/*.json`，重复索引不会
重新 OCR；人工可读的 Markdown 写到 `data/parsed/*.md`。

## 文档 ID 与多型号合并

- 有文字层：`doc_id = uuid5(内容哈希)`
- 扫描件：`doc_id = uuid5(文件字节哈希)`

同一内容以多个型号名发布时，`doc_id` 相同，会被合并成一条文档：

- `file_names` 保留全部文件名
- `product_models` 取并集
- 切片行冗余 `product_models`，支持 `ARRAY_CONTAINS(product_models, "G540")` 过滤

实测 45 份 PDF 合并为 38 份文档，覆盖 6 组同内容多型号文档。

## 切分策略

`RecursiveChunker(chunk_size=500, chunk_overlap=80)`：

1. 先按 Markdown 标题分节，取得 `heading_path`。
2. 节内按分隔符优先级递归切分：段落 → 句号 → 逗号 → 空格 → 硬切。
3. 短节允许合并。若不合并，2 万字的手册会切出 271 块、平均 77 字，
   碎片会淹没检索排序。
4. 相邻窗口按整片回退实现重叠，避免下一块以半句话开头。

每个 chunk 写入：`page_no`、`page_range`、`heading_path`、`section_type`、
`char_count`、`token_count`、`file_name`。`section_type` 区分表格 / 警告 / 正文。

## Milvus schema

阶段 1 的 collection 一次建齐 30 个字段：

| 分组 | 字段 |
|---|---|
| 身份 | `chunk_id`（主键）、`doc_id`、`chunk_index` |
| 内容 | `text`、`file_name` |
| 结构 | `page_no`、`page_range`、`heading_path`、`section_type`、`char_count`、`token_count` |
| 父子预留 | `parent_chunk_id`、`chunk_level` |
| 语义预留 | `summary`、`keywords`、`entity_ids` |
| 权限与生命周期 | `tenant_id`、`is_active`、`created_at`、`extra` |
| 文档冗余 | `file_hash`、`product_models`、`brand`、`product_line`、`category`、`doc_type`、`language`、`doc_version` |
| 向量 | `dense_vector`、`sparse_vector` |

索引：稠密 `AUTOINDEX/COSINE`、稀疏 `SPARSE_INVERTED_INDEX/IP`，
`doc_id`、`tenant_id`、`is_active`、`product_models` 建 `INVERTED`。

`search_dense` 默认强制 `is_active == true` 与租户过滤，软删除与多租户隔离不依赖
调用方自觉。

## 阶段 1 实测结果

| 指标 | 结果 |
|---|---|
| PDF 文件 | 45 |
| 合并后文档 | 38 |
| 扫描件 OCR | 8 份，全部识别出文本 |
| 切片数 | 1497（42.3 万字符，平均约 280 字/块） |
| schema 字段 | 30，预留字段齐全 |
| 型号过滤 | G540 / S520 Gen2 / S540 分别命中 |
| 软删除 | 默认检索不可见，恢复后重新可见 |
| 重建幂等 | 同一文档重复索引后切片数不变 |

复现命令见 [阶段 1 验收](/phases/phase-1)。