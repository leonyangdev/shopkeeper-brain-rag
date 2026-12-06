# 元数据设计

Milvus 加字段需要重建 collection 并重新灌入全部数据，代价极高。
因此字段必须一次建齐，不确定的字段宁可先建成预留字段或塞进 `extra`。

## 为什么去重必须用文件字节哈希

扫描件提取出的文本是空字符串。若用「提取文本的哈希」去重，
5 份互不相关的扫描件会算出相同哈希，被误判成同一份文档。

因此：

- `file_hash` = PDF 字节的 SHA-256，**去重依据**
- `content_hash` = 解析文本的 SHA-256（去空白），**增量更新依据**

## 为什么型号字段是数组

同一份手册常以多个型号名发布，内容完全相同。例如某系列三个型号的用户指南
完全一致，只是文件名不同。

若去重后只保留一个型号，用户问「这个型号怎么加内存」时就检索不到 ——
文档在库里，但型号信息丢了。

因此 `product_models` 与 `file_names` 都是数组，合并时保留全部取值。

## 企业级预留字段

| 能力 | 字段 | 当前状态（阶段 3） |
|---|---|---|
| 多租户 | `tenant_id`（建索引） | 恒为 `default`，检索默认按租户过滤 |
| 权限 | `allowed_roles` | 恒为空 |
| 版本链 | `supersedes`、`effective_date` | 恒为 null |
| 软删除 | `is_active`、`deleted_at` | `is_active` 已生效，检索默认过滤 |
| 分区加速 | `tenant_id` 作 partition key | 字段存在 |
| 稀疏召回 | `sparse_vector` | 阶段 3 起写入；旧索引可用回填脚本补齐 |
| 图谱过滤 | `entity_ids` | 字段已建，恒为空数组 |

`tenant_id` 必须建索引：多租户场景下每个查询都带该过滤条件，
无索引会退化成全表扫描。

## 文档级字段为什么冗余到切片行

Milvus 的标量过滤只能作用于当前 collection 的字段。如果把品牌、型号放在独立的
文档表，`ARRAY_CONTAINS(product_models, "G540")` 就无法与向量检索组合。

因此切片行冗余了文档级的 `file_hash`、`product_models`、`brand`、`product_line`、
`category`、`doc_type`、`language`、`doc_version` 与 `file_name`。代价是存储放大，
换来的是「在 G540 的手册里找内存安装」这类组合过滤能力。

`file_name` 冗余还有第二个原因：检索结果必须直接展示引用来源，而向量检索只返回
切片行；不带文件名就要为每次展示回查文档表，当前架构并没有这样一张表。

## 切片字段的储备

`entity_ids` 为空数组、`parent_chunk_id` 为 null、`chunk_level` 为 `small` ——
这些字段阶段 1 没有业务含义，但阶段 5 做图谱过滤与父子块检索时直接可用，
不需要重建 collection。

完整 schema 与索引定义见 [Indexing Pipeline](/architecture/indexing#milvus-schema)。