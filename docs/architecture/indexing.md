# Indexing Pipeline：从 PDF 到 Milvus 的完整摄取链路

写路径负责把 `data/raw/` 里的 PDF 变成 Milvus 中可检索的切片。阶段 1 完整落地了
这条链路；v2.1 把默认解析切到 MinerU、切片切到 `best_practice`，并在解析与
切片之间增加图片增强。阶段 3 起索引同时写入 `sparse_vector`；实体与父子块
字段仍为阶段 5 预留。

![摄取流水线五阶段：文档、解析、切分、向量化、向量数据库](./images/indexing-pipeline.jpg)

> 图中 Stage 5 的 Vector DB 即 Milvus。v2.1 默认所有 PDF 走 MinerU；
> `PARSER_STRATEGY=auto` 仍保留 PyMuPDF / RapidOCR 路由，用于对比与回退。
> 图片在解析后、切片前由 Qwen2.5-VL 生成标题/描述并上传 MinIO。

## 1. 全景：一条流水线，六类能力模块

编排层只有一个 `IndexingPipeline`，它把六类能力模块串起来：

| 阶段 | 模块 | 具体实现 | 输入 → 输出 |
|---|---|---|---|
| 发现与分组 | 文字层探测、doc_id 去重 | `TextLayerDetector`、`evaluation_source_doc_id` | 目录 → 文档组 |
| 解析 | 解析策略 + 四种解析器 | `AutoDocumentParser`、`PymupdfParser`、`RapidOcrParser`、`MineruParser` | PDF → `ParsedDocument` |
| 图片增强 | 视觉描述 + 对象存储 | `ImageEnricher`、`QwenVlDescriber`、`MinioObjectStore` | `ParsedDocument` → 回写图片 URL 的 `ParsedDocument` |
| 元数据 | 文件名推断 + 多型号合并 | `extract_file_metadata`、`merge_file_metadata` | 文件名 → `DocumentMetadata` |
| 切片 | 策略可插拔（见[切片策略](./chunking-strategy.md)） | `RecursiveChunker`、`BestPracticeChunker` | `ParsedDocument` → `list[Chunk]` |
| 实体抽取 | 阶段 5 预留，当前空实现 | `NullEntityExtractor` | `list[Chunk]` → 同长度 `entity_ids` |
| 向量化 | BGE-M3 本地推理 | `BgeM3Embedder` | 文本 → 1024 维稠密向量 |
| 存储 | Milvus 建表、删除、写入 | `MilvusVectorStore` | `ChunkRecord` → Milvus row |
| 汇总 | 运行报告与结构化日志 | `IndexingReport`、`DocumentSummary` | 运行结果 → 终端输出 |

`PARSER_STRATEGY=mineru` 时所有 PDF 都走 MinerU：命令缺失直接报配置错误，
单文档超时也只用 MinerU 的 `txt` 模式重试一次，不回退 PyMuPDF / RapidOCR。
这样表格与版面结果不会被另一套解析器悄悄替换。

依赖方向严格保持：

```text
scripts/ingest.py（组合根）
        │ 注入具体实现
        ▼
pipeline/indexing.py（编排层，只 import 抽象基类）
        │
        ▼
parsing / chunking / embedding / storage / knowledge_graph（能力层）
        │
        ▼
core / config / utils
```

编排层不 import 任何具体解析器、切片器或存储实现。换实现只改组合根与配置，
流水线代码不动。

### 顶层调用链

```text
scripts/ingest.py: main()
  ├─ build_document_parser(settings)
  ├─ build_chunker(settings)
  ├─ get_embedder(settings)
  ├─ get_vector_store(settings)
  ├─ get_entity_extractor(settings)
  └─ IndexingPipeline(...).index_path()

indexing.py: index_path()
  ├─ _discover()                       收集 PDF
  ├─ store.ensure_collection()         建表（dry_run 跳过）
  ├─ _group_by_document()              探测 + doc_id + 分组
  ├─ _index_group()                    单文档摄取主函数
  ├─ store.flush()
  └─ IndexingReport(...)
```

`index_path` 是批量调度器，`_index_group` 是单文档摄取主函数。阅读源码时先看
`index_path` 的循环，再进入 `_index_group` 看八个关键动作。

## 2. 编排层：`IndexingPipeline`

### 2.1 `index_path` 做了什么

```text
1. _discover(path)                 只收集 .pdf，按文件名排序
2. max_files 截断                  冒烟测试用
3. ensure_collection(recreate)     非 dry_run 时建表
4. for group in _group_by_document(...)
5.   _index_group(group)           单组摄取，异常只记录不中断
6. store.flush()                   非 dry_run 时刷盘
7. 构造 IndexingReport             成功 / 跳过 / 失败 / 总切片数 / 耗时
```

排序不是可有可无的细节：解析顺序决定日志顺序、切片写入顺序和报告顺序。
固定顺序后，两次运行的报告才能直接 diff。

### 2.2 `_index_group` 的八个动作

```text
340  排序，选代表文件
348  parser.parse()                 解析
360  _build_document_metadata()     合并元数据、计算 content_hash
361  chunker.chunk()                切片
368  entity_extractor.extract_batch() 实体抽取（阶段 1 空实现）
377  dry_run 提前返回
385  embedder.embed_documents()     向量化
398  store.delete_by_document()     删旧切片
399  store.upsert()                 写新切片
408  _summarize()                   生成摘要
```

同一文档组只解析排序后的第一份文件。同组内容相同，重复解析纯属浪费，OCR
尤其昂贵。排序保证每次选中的代表文件一致，结果可复现。

### 2.3 失败隔离与重建语义

- 单份文档失败只写入 `failed`，其余文档继续处理。
- `recreate=True` 会先 drop collection，再重新建表。
- 普通重建是「按 doc_id 先删后写」，不是 upsert 覆盖：切片参数变化后 chunk
  数量会变，只 upsert 会留下旧尾部切片。
- `dry_run=True` 只解析、切分、抽实体，不加载嵌入模型，也不写库。

## 3. 文件发现与文档分组

### 3.1 `_discover`

只接受 `.pdf`，目录下按 `sorted(path.glob("*.pdf"))` 返回。路径不存在或目录
中没有 PDF 时抛 `FileNotFoundError`。

### 3.2 第一次打开 PDF：`inspect`

`_group_by_document` 对每份文件调用 `parser.inspect()`，只做文字层探测，
不做 OCR。探测结果 `TextLayerReport` 包含：

- `page_texts`：逐页原始提取文本，`sort=False`
- `page_count`、`char_count`
- `empty_page_numbers`
- `has_text_layer`

判定口径是「各页去首尾空白后的字符总数 < 100 即视为扫描件」。这个阈值与
`utils/hashing.py` 的 `looks_scanned` 共用同一个常量，避免两处口径漂移。

> `sort=False` 是硬性要求。改成 `True` 会改变文本顺序，进而改变内容哈希与
> doc_id，评测集的 `expected_doc_ids` 会全部失配。

### 3.3 doc_id：决定去重与合并

```text
有文字层：doc_id = uuid5(NAMESPACE_URL, "text:" + sha256(逐页文本))
扫描件：  doc_id = uuid5(NAMESPACE_URL, "pdf:" + sha256(PDF 字节))
```

文件名不参与计算。于是：

- 同一份手册改成多个型号名发布 → 文本相同 → doc_id 相同 → 合并
- 文件字节相同、只是改名 → 扫描件 doc_id 也相同
- 内容真的不同（比如封面型号文字不同）→ 哈希不同 → 不会合并

实测 45 份 PDF 合并为 38 份文档，覆盖 6 组同内容多型号文档。合并后：

- `file_names` 保留全部文件名
- `product_models` 取并集
- 切片行冗余 `product_models`，支持 `ARRAY_CONTAINS(product_models, "G540")`

### 3.4 两次打开 PDF 的分工

| 阶段 | 调用 | 成本 | 目的 |
|---|---|---|---|
| 分组 | `inspect()` | 低，只提取文字 | 算 doc_id、发现重复组 |
| 摄取 | `parse()` | 高，可能 OCR | 只解析每组代表文件 |

这就是为什么同一份 PDF 会被打开两次。第一遍很便宜，第二遍只对代表文件执行。

## 4. 解析模块

### 4.1 文字层探测：`TextLayerDetector`

职责是判断「这份 PDF 有没有可用文字层」。它只打开 PDF、逐页 `get_text`，
不识别标题、不做 OCR。探测结果会一路传给 `parse()`，避免解析时重复打开。

### 4.2 路由：`AutoDocumentParser`

`AutoDocumentParser` 是策略层，实现 `BaseDocumentParser`。它按
`PARSER_STRATEGY` 路由：

| 策略 | 行为 |
|---|---|
| `auto`（默认） | 有文字层走 PyMuPDF，否则走 OCR |
| `text_layer` | 强制 PyMuPDF |
| `ocr` | 强制 OCR |
| `mineru` | 强制 MinerU；命令缺失直接报错，不回退旧 OCR |

`auto` 还有一个兜底：探测器说有文字层，但 PyMuPDF 实际抽出 0 字符（字体未
嵌入、加密、文字层损坏），会打 warning 并改用 OCR 重试一次。不兜底就会静默
丢掉整份文档。

解析完成后，策略层统一写 `data/parsed/*.md`。具体解析器只负责自己的缓存，
人工可读产物的行为在两条路径上保持一致。

### 4.3 文字层解析：`PymupdfParser`

**它解决的问题**：`page.get_text()` 只能拿到纯文本，丢掉字号与加粗信息，而
手册标题恰恰没有稳定的语义标记。因此改用 `get_text("dict", sort=False)`，
按 span 拿到字号、字体名、加粗 flags。

流程：

```text
1. 逐页 get_text(sort=False)          → page_texts（与 doc_id 口径一致）
2. 逐页 _extract_layout()             → LayoutLine(text, font_size, bold)
3. estimate_body_font_size()          → 按字符数加权的正文字号众数
4. MarkdownBuilder.add_line()         → 识别标题，加 # 前缀
5. build()                            → Markdown + page_offsets
```

为什么正文用「按字符数加权的众数」而不是平均值：手册里标题字号很大，但字符
数占比极小。平均值会被少数大标题拉高，导致后续标题阈值整体偏移；众数更稳。

标题识别的规则见下一节。解析状态：

- 全部页有文字 → `SUCCESS`
- 部分页为空（例如整页插图）→ `PARTIAL`
- 字符数为 0 → `FAILED`

即使 `FAILED` 也会返回 `ParsedDocument`，由上层决定是否改走 OCR。解析器不
用异常表达「内容为空」，因为「空」和「崩溃」是两种不同情况。

### 4.4 标题识别：`heading_detector`

PDF 没有「这是标题」的语义标记，只能启发式判断。规则按可靠性排序：

1. **编号规则**（最可靠）
   - `第3章` / `第三章` / `第 3 篇` → 一级
   - `第3节` → 二级
   - `一、概述` → 一级
   - `（一）安装步骤` → 二级
   - `3.2 硬件安装` → 按点号数量确定层级，最多 4 级
2. **字号规则**（仅文字层 PDF）
   - 字号 / 正文字号 ≥ 1.25 → 一级
   - ≥ 1.1 → 二级
3. **加粗兜底**
   - 加粗、长度 ≤ 40、不以句末标点结尾 → 三级

排除条件：

- 长度 > 60 字直接当正文
- 以 `。`、`；`、`，`、`;`、`,` 结尾的短行更可能是正文
- 编号后必须有至少 2 个字的标题文字

OCR 路径拿不到字号，只保留编号规则。两条路径共用同一套函数，保证编号型标题
在文字层与扫描件上产生一致的 `heading_path`。

### 4.5 Markdown 组装：`MarkdownBuilder`

`MarkdownBuilder` 逐页接收 `LayoutLine`：

- `start_page()` 记录当前 Markdown 长度作为页起点
- `add_line()` 识别标题，写成 `# 标题` 或纯文本
- 空行丢弃，避免切分器在空白处浪费 chunk 配额
- `build()` 返回 `(markdown, page_offsets)`

页码不插入正文，而是用偏移表记录。原因是页分隔符（`\f`、注释标记）会进入
向量化文本，污染语义，也会出现在用户看到的引用片段里。切分后用
`ParsedDocument.page_no_at(offset)` 二分查找即可还原页码。

### 4.6 扫描件解析：`RapidOcrParser`

**为什么默认 RapidOCR**：模型随包分发、onnxruntime 纯 CPU 可跑、无需下载权重。
阶段 1 的目标是让 8 份扫描件稳定入库，MinerU 的表格能力在这个阶段属于过度
引入。两者都实现 `BaseParser`，切换只改 `OCR_ENGINE`。

流程：

```text
1. 计算 PDF 字节哈希
2. 查缓存（file_hash + engine + dpi）
3. 命中 → 直接返回 ParsedDocument
4. 未命中 → 逐页 get_pixmap(dpi=200)
5. RapidOCR 识别每个文本框，过滤置信度 < 0.5
6. 按 y 坐标聚类成行，行内按 x 排序拼接
7. MarkdownBuilder 组装 Markdown + page_offsets
8. char_count > 0 时写缓存
```

关键细节：

- **逐页 OCR**：页码是引用溯源的核心字段，逐页渲染天然保留页边界。
- **y 聚类容差 12px**：200 DPI 下正文行高约 20~30px，12px 能容忍轻微倾斜，
  又不会把相邻两行并成一行。
- **行内按 x 排序**：OCR 返回的文本框顺序不保证是阅读顺序，同一行的左右
  文本框必须按 x 拼接，否则一句话会被拆成互不相邻的两段。
- **置信度 0.5**：低于阈值的文本框丢弃，减少噪声。
- **只缓存非空结果**：全空结果多为引擎异常或参数错误，缓存后修好参数重跑
  仍会拿到空结果。

已知局限：双栏排版按「同一水平带内左右拼接」处理，不完全等于人眼先读完
左栏再读右栏。当前语料以单栏手册为主，接受这一取舍；若后续大量出现双栏
文档，应换带版面分析的引擎。

### 4.7 MinerU 解析：`MineruParser`

v2.1 默认所有 PDF 走 MinerU。它通过子进程调用无状态批处理入口：

```bash
mineru-kit parse input.pdf -o output_dir -p all -f zip --tier standard --ocr-mode auto
```

关键点：

- **`-p all` 必须显式写**：`mineru` 文档库入口默认只解析前 10 页，长手册会被
  静默截断。
- **`-f zip`**：zip 里同时有 `markdown.md`、`middle_json.json` 与 `images/`。
  `middle_json` 的 `page_idx` 用来恢复页边界，`images/` 用来做图片增强。
- **header 过滤**：MinerU 会把部分正文标成 `header`，不能整类丢弃。现在只丢弃
  同一文本出现 3 次以上的跨页页眉；q018 的「注释」段落就是靠这条规则恢复的。
- **超时重试**：`auto` 模式在个别数字版 PDF（L420x）上会挂起，超时后改用
  MinerU 的 `txt` 模式重试一次；仍然不回退 PyMuPDF / RapidOCR。
- **缓存**：引擎名 `mineru4_zip_v2`，解析逻辑变化时旧缓存自动失效。

图片会在解析后复制到 `data/images/{file_hash}/`，由 `ImageEnricher` 生成标题/
描述、上传 MinIO，并把 URL 回写到 Markdown。

### 4.8 图片增强：`ImageEnricher`

```text
MinerU images/
  → 小图跳过（宽或高 < 80）
  → Qwen2.5-VL 生成 {title, description}
  → 压缩 JPEG（最大宽 1600，质量 88）
  → MinIO: shopkeeper-images/{doc_id}/{image_id}.jpg
  → Markdown: ![title](url) + 图片说明
  → 随正文切片（图片不单独成 chunk）
```

设计取舍：

- 图片不进入向量库、不单独检索，避免把「图片语义」和「正文语义」拆成两套
  召回；标题/描述进入正文切片，检索命中正文时前端按 URL 展示原图。
- 描述失败仍上传通用标题，上传失败保留原始引用，不阻断整篇文档入库。
- 描述 sidecar（`*.desc.json`，含 `source_hash`）避免重复索引时重复跑视觉模型。
- 图片替换后按替换位置修正 `page_offsets`，否则后续 chunk 页码会整体错位。

### 4.9 缓存：`ParsedCache`

缓存键是 `file_hash + engine + dpi`：

```text
data/parsed/<file_hash>.rapidocr.dpi200.json
data/parsed/<file_hash>.mineru4_zip_v2.dpi0.json
```

为什么不是文件名：文件被替换但同名时，文件名做键会返回过期结果；字节哈希
才能准确失效。为什么键里带引擎和 DPI：换引擎或改分辨率后，旧结果不再等价。

JSON 里保存 `cache_version`、逐页文本、Markdown、`page_offsets`、解析方式与
状态。解析逻辑升级后递增 `CACHE_VERSION`，旧缓存自动失效。缓存损坏时返回
`None` 并重算，不让索引失败。

另外还有人工可读的 `data/parsed/*.md`，按原文件名命名。它不参与索引，只用于
阅读与评测出题。因此目录里 **md 数量 ≠ json 数量**：

- 每个文档都写 md → 38 个
- 只有扫描件写 OCR JSON → 8 个

## 5. 元数据模块

### 5.1 从文件名提取：`extract_file_metadata`

厂商手册的封面与页眉格式各异，正文提取型号召回率不稳定；文件名是企业文档
管理中最规范的部分，规则明确、可测试、可解释。当前语料只有 45 份，规则覆盖
成本远低于训练模型或调 LLM。

提取字段：

| 字段 | 规则示例 |
|---|---|
| `brand` | 华为 / H3C / Aolynk / 迅饶 / hak180 / 优利德 |
| `product_line` | 擎云 / MateBook / MateStation / 显示器 / 网关 / 仪器 |
| `product_models` | 按品牌分支正则提取，如 `UT105+`、`G540`、`B3-241H` |
| `category` | 产品线映射到 pc / monitor / gateway / instrument |
| `doc_type` | 安全手册 / 配置说明 / 用户手册 |
| `language` | 中文 / 英文 |
| `doc_version` | 文件名括号中的版本段 |

无法判断的字段留空，不做猜测。猜错型号比留空更糟，因为错误元数据会直接
导致按型号过滤时召回错误文档。

### 5.2 多型号合并：`merge_file_metadata`

同一 doc_id 的文件组可能来自多个型号名：

- `product_models` 取并集，保持出现顺序
- `doc_version` 去重后用 `|` 连接
- 其余标量取第一个非空值

合并后的 `DocumentMetadata` 还包含：

- `file_hash`：取组内最小哈希，保证稳定
- `content_hash`：解析后最终文本哈希（扫描件即 OCR 文本）
- `extra.file_hashes`：组内全部哈希，供后续增量检测按文件粒度比对
- `extra.merged_files`：合并文件数

> `content_hash` 必须等解析完成后计算。扫描件原始提取文本是空字符串，若在
> 解析前计算，所有扫描件的 `content_hash` 都相同，增量检测完全失效。

## 6. 切片模块：`RecursiveChunker` 深挖

> v2.1 默认使用 `best_practice` 300/30；本节保留 `recursive` 的完整拆解，
> 用于理解两套策略的差异。`best_practice` 的标题切分、超长递归与短块合并见
> [切片策略 v2.1](./chunking-strategy.md)。

### 6.1 契约与类

`BaseChunker` 只定义一件事：

```python
def chunk(
    self,
    document: ParsedDocument,
    metadata: DocumentMetadata,
) -> list[Chunk]:
    ...
```

它接收完整 `DocumentMetadata` 而不是只接收 doc_id，因为切片元数据要继承
租户、文件名等文档级字段；如果只传 doc_id，切片器还得回查文档，制造不必要
的依赖。切片器也不负责向量化：切片是纯文本操作，向量化是模型操作，分开后
单测可以在不加载模型的前提下覆盖所有切分边界。

`RecursiveChunker` 是阶段 1 的具体实现：

```python
RecursiveChunker(chunk_size=500, chunk_overlap=80)
```

构造时校验：

- `chunk_size > 0`
- `chunk_overlap >= 0`
- `chunk_overlap < chunk_size`，否则窗口无法前进

### 6.2 `chunk()` 的四个阶段

```text
chunk(document, metadata)
  │
  ├─ 0. 空文档检查：markdown.strip() 为空 → 返回 []
  │
  ├─ 1. _split_sections(markdown)
  │     按 Markdown 标题切成节，得到 heading_path
  │
  ├─ 2. _split_section(section, piece_limit)
  │     节内按分隔符优先级切成 ≤ 420 字的片段
  │
  ├─ 3. _merge_with_overlap(pieces)
  │     把片段合并成 ≤ 500 字的窗口，并让相邻窗口重叠
  │
  └─ 4. 逐窗口构造 Chunk
        计算页码、页码范围、标题路径、版面类型、字符数、token 数
```

注意 `piece_limit = chunk_size - chunk_overlap = 420`。先切 420 的片段，再合并
到 500，是为了给重叠预留空间：如果片段本身就是 500，合并时再加回退片段就会
超过上限。

### 6.3 第一步：按标题分节 `_split_sections`

逐行扫描 Markdown：

```text
遇到 "# 3.2 硬件安装"
  ├─ 把当前节 flush 掉
  ├─ 计算 level = 2
  ├─ 标题栈回退到所有 level < 2 的项
  ├─ 压入 (2, "3.2 硬件安装")
  └─ current_path = "第3章 > 3.2 硬件安装"
```

要点：

- 标题行本身进入该节内容，但去掉 `#` 前缀。标题通常包含「内存安装」这类
  高价值检索词，丢掉会让标题正文分离后召回变差。
- 标题栈保证路径不会出现 `2.1 > 3.2` 这种非法嵌套。
- 第一个标题之前的前言（封面、目录）作为 `heading_path=""` 的一节保留。
- 空文档不会进入这里，`chunk()` 已提前返回。

### 6.4 第二步：节内切片段 `_split_section`

一节可能有几千字，超过嵌入模型的有效语义窗口，必须继续切。它维护一个
`buffer` 和 `buffer_offset`：

```text
for (offset, raw_line) in section.lines:
    空行 → 只在 buffer 非空时补一个换行
    非空 → buffer_offset 首次记录行偏移
           buffer += raw_line
           while len(buffer) > 420:
               cut = _best_cut(buffer, 420)
               piece = buffer[:cut].strip()
               buffer = buffer[cut:]
               buffer_offset += cut
末尾剩余 buffer → 最后一个 piece
```

每个 `_Piece` 保存：

- `text`：片段文本
- `offset`：片段在 Markdown 中的起始偏移，用于反查页码
- `heading_path`：所属节的路径

偏移必须跟着 `cut` 前进。否则后续所有 chunk 的页码都会错位，引用溯源失效。

### 6.5 第三步：找切点 `_best_cut`

```python
_SEPARATORS = ("\n\n", "\n", "。", "！", "？", "；", "，", " ")
```

在 `[limit * 0.4, limit)` 区间内，按分隔符优先级从高到低找最后一个匹配：

1. 空行（段落边界）
2. 换行
3. 句号
4. 感叹号 / 问号
5. 分号
6. 逗号
7. 空格（英文长句）
8. 都找不到 → 硬切在 `limit`

`0.4` 的下限是为了避免切点太靠前，产生只有几个字的碎片。返回值包含分隔符
本身（`position + len(separator)`），所以句号会留在前一个片段末尾，不会出现
下一块以「，」开头。

### 6.6 第四步：合并窗口与重叠 `_merge_with_overlap`

先合并：

```text
从 pieces[index] 开始
  不断加入后续 piece，直到 len(text) + len(next) + 1 > 500
  用 "\n" 拼接，strip()
  记录窗口文本、首片段 offset、首片段 heading_path
```

再重叠：

```text
cursor = 窗口结束后的第一个片段
若 overlap == 0：index = cursor
否则：
  back = cursor
  overlap_chars = 0
  probe = cursor - 1
  while probe > index and overlap_chars < 80:
      overlap_chars += len(pieces[probe].text)
      back = probe
      probe -= 1
  index = back if back > index else cursor
```

关键设计是「回退整片」而不是字符级复制：

- 字符级复制会让下一块以半句话开头，污染嵌入语义
- 回退整片保证重叠部分是完整句子/段落
- 实际重叠量可能略大于 80，这是有意接受的代价
- `back > index` 的兜底保证循环一定前进，不会死循环

`heading_path` 取窗口起点所在节。窗口可能合并了后续短节，但引用展示以起点
章节为准最符合读者预期。

### 6.7 构造 `Chunk`：页码与元数据

每个窗口生成一个 `Chunk`：

| 字段 | 计算方式 |
|---|---|
| `chunk_id` | `{doc_id}_c{index:04d}` |
| `doc_id` | 继承文档元数据 |
| `chunk_index` | 文档内从 0 递增 |
| `file_name` | 代表文件名 |
| `page_no` | `document.page_no_at(start_offset)` |
| `page_range` | 起始页到结束页的闭区间元组 |
| `heading_path` | 窗口起点所在节的路径 |
| `section_type` | 表格 / 警告 / 正文 |
| `char_count` | `len(text)` |
| `token_count` | `estimate_token_count(text)` |
| `tenant_id` | 继承文档元数据 |
| `is_active` | `True` |

页码用二分查找：

```python
safe_offset = max(0, min(offset, page_offsets[-1]))
index = bisect_right(page_offsets, safe_offset) - 1
return index + 1
```

越界时钳制到第一页或最后一页，避免切片尾部换行导致抛错。跨页 chunk 记录
`page_range`，引用时可以显示「第 12~13 页」。

`section_type` 是粗分类：

- `|` 出现 ≥ 4 次，或 Tab ≥ 2 次 → `TABLE`
- 含「警告 / 注意 / 危险 / 小心 / 严禁」→ `WARNING`
- 其余 → `BODY`

阶段 1 不改变切分行为，只把类型写进元数据，供阶段 5 的分类型策略使用。

### 6.8 为什么先按标题分节，又允许短节合并

`heading_path` 是引用溯源与后续精排的重要特征，不能让一个 chunk 横跨两个
完全不同的章节。但手册里大量「3.2.1 电池」这类小节只有一两行，如果每节强制
独立成 chunk，会产生大量几十字的碎片。

反例：一份 2 万字的手册按「每节至少一块」切，实测会切出 271 块、平均 77 字。
碎片既浪费向量库空间，也让检索排序被低信息量文本淹没。折中方案是：

- 标题仍是优先切分点
- 相邻短节可以合进同一个窗口
- `heading_path` 取窗口起点所在节

最终语料 42.3 万字符切成 1497 块，平均约 280 字/块。

### 6.9 边界情况

| 情况 | 行为 |
|---|---|
| Markdown 为空 | 返回空列表，不抛异常 |
| 切片结果为空 | `_index_group` 返回 `None`，上层记为 skipped |
| 重叠 ≥ 块大小 | 构造时抛 `ValueError` |
| 单节超长且无分隔符 | 硬切在 420，保证循环前进 |
| 跨页 chunk | `page_no` 取起始页，`page_range` 记录完整范围 |
| 表格 / 警告 | 写 `section_type`，不改变切分 |

## 7. 实体抽取：阶段 5 的预留

阶段 1 注入 `NullEntityExtractor`：

```python
extractions = self._entity_extractor.extract_batch(chunks)
chunks = [
    replace(chunk, metadata=replace(chunk.metadata, entity_ids=extraction.entity_ids))
    for chunk, extraction in zip(chunks, extractions, strict=True)
]
```

空对象返回与切片等长的结果，`entity_ids` 写空元组。业务代码不需要任何
`if settings.enable_graph` 判断，Milvus schema 里的 `entity_ids` 也从阶段 1
就存在。阶段 5 换成真实抽取器时，这段编排代码与存储 schema 都不需要改。

## 8. 向量化：`BgeM3Embedder`

阶段 1 只写稠密向量：

```python
embedding = self._embedder.embed_documents(
    [chunk.text for chunk in chunks],
    with_sparse=True,
)
```

实现细节：

- 模型：`BAAI/bge-m3`，本地 HuggingFace 缓存，`HF_HUB_OFFLINE=1`
- 设备：`auto` 解析为 CUDA / MPS / CPU；非 CPU 用 fp16
- 批大小：8
- 最大长度：1024 token
- 输出：1024 维稠密向量 + 稀疏 lexical weight
- 稀疏输出：阶段 1/2 显式关闭，阶段 3 起默认写入 `sparse_vector`

为什么不用 sentence-transformers：它只能拿到稠密向量，拿不到 BGE-M3 的稀疏
权重。用 `FlagEmbedding.BGEM3FlagModel` 一次前向即可同时输出稠密与稀疏；
阶段 3 只是打开 `with_sparse=True`，不需要换模型，也不需要重新解析或切片。

模型加载时按 `FlagEmbedding` 的签名自适应 `device` / `devices` 参数，避免
锁死版本；传入本地 snapshot 目录而不是仓库 ID，避免初始化时联网。

## 9. 存储：`MilvusVectorStore`

### 9.1 schema 一次建齐

Milvus 加字段必须重建 collection 并重灌全部数据，因此阶段 1 一次建好 30 个
字段：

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

### 9.2 索引

- 稠密：`AUTOINDEX` + `COSINE`（BGE-M3 向量已归一化）
- 稀疏：`SPARSE_INVERTED_INDEX` + `IP`
- 标量：`doc_id`、`tenant_id`、`is_active`、`product_models` 建 `INVERTED`

Milvus 的标量过滤没有索引时会全表扫描。多租户场景下 `tenant_id` 不建索引
是致命的；`is_active` 与 `product_models` 是高频过滤条件，同理。

### 9.3 写入语义

```text
delete_by_document(doc_id)  先物理删除该文档全部旧切片
upsert(records)             分批写入新切片
flush()                     整批结束后刷盘
```

先删后写保证幂等：切片参数变化后 chunk 数量会变，只 upsert 会留下旧尾部。
软删除是另一个接口 `set_document_active(doc_id, active=False)`，两者语义
不同，不能混用。

`search_dense` 默认强制 `is_active == true` 与租户过滤，软删除与多租户隔离
不依赖调用方自觉。

## 10. 报告与可观测

每份文档成功索引后生成 `DocumentSummary`：

- `doc_id`、`file_names`、`product_models`
- `parse_method`、`parse_status`
- `page_count`、`char_count`、`chunk_count`
- `merged_files`

整批生成 `IndexingReport`：

- `documents`：成功摘要
- `skipped`：`(文件名, 原因)`，例如「扫描件（已禁用 OCR）」
- `failed`：`(文件名, 错误)`
- `total_chunks`、`duration_seconds`、`dry_run`

日志使用 `structlog`，关键事件包括：开始索引、解析文档、命中 OCR 缓存、
文档已写入、索引完成、单文档失败。日志字段是结构化的，便于后续接入监控。

## 11. 运行与复现

```bash
# 索引 data/raw
uv run python scripts/ingest.py

# 清库重建
uv run python scripts/ingest.py data/raw --recreate

# 只解析与切片，不加载模型、不写库
uv run python scripts/ingest.py data/raw --dry-run

# 跳过扫描件
uv run python scripts/ingest.py data/raw --no-ocr

# 只处理前 N 个文件，用于冒烟测试
uv run python scripts/ingest.py data/raw --limit 5
```

### 11.1 查看各阶段中间产物

想逐阶段核对「分组结果、解析结果、元数据、切片、实体抽取、向量化」时，加
`--dump-intermediates`：

```bash
# 只解析一篇，输出到 data/intermediates/
uv run python scripts/ingest.py data/raw --limit 1 --dump-intermediates

# 自定义目录
uv run python scripts/ingest.py data/raw --limit 1 --dump-dir /tmp/rag-debug
```

每份文档一个目录，目录名由 `doc_id` 前 12 位与代表文件名组成：

```text
data/intermediates/83b318be-c28_Aolynk_CB304n_Cable网桥_用户手册/
├── 01_group.json                  # _group_by_document 的分组结果
├── 02_parsed.json                 # ParsedDocument：逐页文本、markdown、page_offsets
├── 03_metadata.json               # 合并后的 DocumentMetadata
├── 04_chunks.json                 # 切片结果（text + 完整 metadata）
├── 05_extractions.json            # 每个 chunk 的实体/关系抽取结果
├── 06_chunks_with_entities.json   # 回写 entity_ids 后的最终切片
├── 07_embedding.json              # 每个 chunk 的向量维度与 L2 范数（不存完整向量）
└── 08_write.json                  # 实际写入 Milvus 的 chunk_id 清单
```

`dry_run` 模式不会执行向量化与写入，因此只有 `01`~`06`，并额外写
`07_dry_run.json` 记录本次试运行的切片数。阶段 1 的 `entity_ids` 为空数组，
这是 `NullEntityExtractor` 的预期结果；阶段 5 接入真实抽取器后，同样位置会
出现实体与关系。

中间产物默认关闭，因为正常索引时重复写全文会放大磁盘占用。也可以用
`INTERMEDIATE_DUMP_ENABLED=true` 与 `INTERMEDIATE_DUMP_DIR` 在 `.env` 中
长期开启。

阶段 1 实测：

| 指标 | 结果 |
|---|---|
| PDF 文件 | 45 |
| 合并后文档 | 38 |
| 扫描件 OCR | 8 份，全部识别出文本 |
| 切片数 | 1497（42.3 万字符，平均约 280 字/块） |
| v2.1 切片数 | 2592（MinerU + `best_practice` 300/30） |
| v2.1 解析 | 38/38 份 MinerU，0 failed；L420x 用 `standard + txt` |
| schema 字段 | 30，预留字段齐全 |
| 型号过滤 | G540 / S520 Gen2 / S540 分别命中 |
| 软删除 | 默认检索不可见，恢复后重新可见 |
| 重建幂等 | 同一文档重复索引后切片数不变 |

复现命令见 [阶段 1 验收](/phases/phase-1)。

## 12. 扩展点与已知限制

### 12.1 如何替换实现

| 扩展 | 做法 |
|---|---|
| 新解析器 | 实现 `BaseParser`，在 `parsing/factory.py` 注册 |
| 新 OCR 引擎 | 实现 `BaseParser`，接入 `_build_ocr_parser` |
| 新切片器 | 实现 `BaseChunker`，改 `build_chunker` |
| 新向量库 | 实现 `BaseVectorStore`，改 `storage/factory.py` |
| 新实体抽取 | 实现 `BaseEntityExtractor`，阶段 5 替换空对象 |

编排层不需要改。这是依赖倒置的直接收益。

### 12.2 已知限制

- MinerU 适配器已在本机全量实测（38/38）；L420x 的 `auto` 模式会挂起，使用
  `txt` 模式，但仍属于 MinerU。
- 图片不单独成 chunk，只把标题/描述写回正文切片；纯图片证据的召回依赖视觉
  描述质量。
- v2.1 报告的 `exact_code` 33.33% 受 MPS 查询嵌入与默认 ef 影响；阶段 3 用
  同一索引、CPU + ef=512 重跑稠密基线为 62.50%。旧数字不能直接当作技术基线。
- 增量更新还没接：当前是全量扫描 + 按 doc_id 先删后写。
- `sparse_vector` 自阶段 3 起写入；`entity_ids`、`parent_chunk_id` 等字段仍为
  阶段 5 预留。旧索引可用 `scripts/backfill_sparse_vectors.py` 只回填稀疏向量，
  不重新解析、不重新切片。

## 13. 源码索引

| 模块 | 路径 |
|---|---|
| 编排 | [`pipeline/indexing.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/pipeline/indexing.py) |
| 解析契约 | [`parsing/base.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/parsing/base.py) |
| 解析路由 | [`parsing/auto_parser.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/parsing/auto_parser.py) |
| PyMuPDF | [`parsing/pymupdf_parser.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/parsing/pymupdf_parser.py) |
| RapidOCR | [`parsing/rapidocr_parser.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/parsing/rapidocr_parser.py) |
| MinerU | [`parsing/mineru_parser.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/parsing/mineru_parser.py) |
| 图片描述 | [`image_processing/qwen_vl_describer.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/image_processing/qwen_vl_describer.py) |
| 图片增强编排 | [`pipeline/image_enrichment.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/pipeline/image_enrichment.py) |
| 标题识别 | [`parsing/heading_detector.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/parsing/heading_detector.py) |
| Markdown 组装 | [`parsing/markdown_builder.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/parsing/markdown_builder.py) |
| 缓存 | [`parsing/parsed_cache.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/parsing/parsed_cache.py) |
| 元数据 | [`parsing/metadata_extractor.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/parsing/metadata_extractor.py) |
| 切片契约 | [`chunking/base.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/chunking/base.py) |
| 递归切片 | [`chunking/recursive.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/chunking/recursive.py) |
| 最佳实践切片 | [`chunking/best_practice.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/chunking/best_practice.py) |
| 向量化 | [`embedding/bge_m3_embedder.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/embedding/bge_m3_embedder.py) |
| 存储 | [`storage/milvus_store.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/src/shopkeeper_brain/storage/milvus_store.py) |
| 组合根 | [`scripts/ingest.py`](https://github.com/leonyangdev/shopkeeper-brain-rag/blob/main/scripts/ingest.py) |