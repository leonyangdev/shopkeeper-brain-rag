# v2.1 · 可插拔切片策略与 MinerU 解析

v2.1 在不改动默认行为的前提下，新增两件事：

1. **MinerU 作为整篇 PDF 解析器**：通过配置即可让所有 PDF 走 MinerU 的版面模型，
   替代 PyMuPDF 的文字层提取。
2. **可插拔切片策略**：切片逻辑抽象为「策略接口 + 注册表 + 工厂」，新增
   `best_practice` 策略（标题切分 + 超长递归切分 + 短块合并），默认的
   `recursive` 策略保持原样。

> 默认配置仍是 `PARSER_STRATEGY=auto` + `CHUNK_STRATEGY=recursive`，v2.0 的解析与
> 切分行为完全不变。v2.1 的实际 `.env` 已切到 `mineru` + `best_practice`；
> 保留默认值是为了让未安装 MinerU 的环境仍能启动。

## 1. 为什么不是直接在原有切分器里加分支

如果在 `RecursiveChunker` 里写 `if strategy == "best_practice"`，会带来三个问题：

- 两套切分算法的参数、边界条件、元数据都会纠缠在同一个类里，改一处可能影响另一处；
- 每新增一种策略都要修改这个类，违背「新增实现即可用」的目标；
- 单测无法只覆盖新策略而不承担旧策略的回归风险。

因此 v2.1 把「策略实现」与「策略装配」彻底分开：

```text
BaseChunker（契约）
    ├── RecursiveChunker       默认策略，文件与逻辑未改动
    └── BestPracticeChunker    v2.1 新增策略
              │
              ▼
        register_chunker("名字")   注册表（registry.py）
              │
              ▼
        build_chunker(settings)    工厂（factory.py）
              │
              ▼
        CHUNK_STRATEGY=...         配置切换
```

`builtin.py` 是唯一维护「内置策略清单」的地方；`factory.py` 与索引流水线只认注册表，
不认识任何具体策略。

## 2. 使用方式

### 2.1 只切换切片策略

```bash
# 保持原解析路径，只启用新的切片策略
CHUNK_STRATEGY=best_practice \
  uv run python scripts/ingest.py data/raw --recreate
```

对应的 `.env` 配置：

```dotenv
CHUNK_STRATEGY=best_practice
BEST_PRACTICE_CHUNK_SIZE=300
BEST_PRACTICE_CHUNK_OVERLAP=30
BEST_PRACTICE_MIN_CHUNK_SIZE=80
```

### 2.2 全量使用 MinerU 解析

MinerU 不写进 `pyproject.toml`，而是用 `uv tool` 装在隔离环境里。项目代码只通过
子进程调用它的 CLI，不 `import mineru`，因此不装 MinerU 时项目仍可正常使用 RapidOCR。

```bash
# 1. 隔离安装（不会改动项目 .venv 与 uv.lock）
uv tool install mineru

# 2. 下载模型（Apple Silicon 默认 torch + MPS；国内建议用 modelscope 源）
mineru-kit models download --tier standard --source modelscope
mineru-kit models verify --tier standard

# 3. 启用本地托管解析服务并启动
mineru config set parse_server.local.managed_tier standard
mineru config set parse_server.local.mode managed
mineru server restart
mineru server status --json   # 等到 parse_server.local.healthy=true
```

然后：

```bash
PARSER_STRATEGY=mineru CHUNK_STRATEGY=best_practice \
  uv run python scripts/ingest.py data/raw --recreate
```

MinerU 的 CLI 名、超时与档位可配置：

```dotenv
PARSER_STRATEGY=mineru
# mineru-kit 是无状态批处理入口，默认解析全部页面；
# mineru 是文档库入口，默认只解析前 10 页，不适合索引流水线。
MINERU_COMMAND=mineru-kit
MINERU_TIMEOUT_SECONDS=1800
MINERU_TIER=standard
```

MinerU 4.x 的 CLI 与 2.x/3.x 不兼容：旧参数 `mineru -p ... -m auto` 已废弃，
适配器现在调用 `mineru-kit parse <pdf> -o <dir> -p all -f middle_json`，并从
middle JSON 的 `pages[].blocks[]` 恢复页边界、标题层级与正文。`MINERU_TIER`
必须与本地已下载的模型档位一致。

如果配置了 `PARSER_STRATEGY=mineru` 但命令不存在，工厂会直接抛 `ConfigError`，
**不会静默回退到 PyMuPDF** —— 用户明确选择 MinerU 时，静默换引擎会让表格还原
效果的评估失真。

### 2.3 先试跑，不写向量库

```bash
CHUNK_STRATEGY=best_practice \
  uv run python scripts/ingest.py data/raw --dry-run --limit 3 --dump-intermediates
```

中间产物会写到 `data/intermediates/`，其中 `04_chunks.json` 可以直接检查新策略的
切片文本、`heading_path`、页码与 `extra` 元数据。

## 3. 两种切片策略的差异

| 维度 | `recursive`（默认） | `best_practice`（v2.1） |
|---|---|---|
| 长度上限 | `CHUNK_SIZE`，默认 500 | `BEST_PRACTICE_CHUNK_SIZE`，默认 300 |
| 重叠 | `CHUNK_OVERLAP`，默认 80 | `BEST_PRACTICE_CHUNK_OVERLAP`，默认 30 |
| 标题切分 | 先按标题分节，但短节会合并进 500 字窗口 | 每个 h1~h4 标题独立成块，再做同父标题合并 |
| 短块处理 | 相邻短节合并进同一窗口 | 小于 80 字的块按「最近父标题相同」双向贪心合并；只有标题的块并入下一块 |
| `heading_path` | 取窗口起点所在节 | 取块的真实标题路径，精确到最近标题 |
| 标题行 | 去掉 `#` 前缀 | 保留标题行（含 `#`），与参考脚本一致 |
| 额外元数据 | 无 | `extra` 写入 `title` / `parent_title` / `file_title` / `part` |
| 分块序号 | 不区分 | 同一父标题被拆成多块时写入 `part=1..n` |
| 适用场景 | 长上下文、希望一个切片覆盖完整小节 | 问答检索、希望切片短而聚焦，引用定位更精确 |

两者的 `ChunkMetadata` 字段（`chunk_id`、`page_no`、`heading_path`、
`section_type` 等）完全一致，下游向量化、存储、检索代码不需要任何改动。

> `chunk_size` 不是硬上限：短块合并可能让最终切片略超上限（参考脚本实测
> 300 字配置会产出 347 字的切片）。这是规则本身的取舍 —— 保住同源语义比
> 死守字符数更重要。

## 4. MinerU 解析策略

新增的 `MineruDocumentParser` 实现 `BaseDocumentParser` 契约：

- `inspect()` 仍用 `TextLayerDetector` 探测文字层，供流水线计算 `doc_id`；
- `parse()` 把整篇 PDF 交给 `MineruParser`，产出与旧路径结构一致的
  `ParsedDocument`（逐页文本 + Markdown + 页偏移）；
- 解析结果按文件哈希缓存，重建索引时不会重复跑 MinerU；
- 同时把可读 Markdown 写到 `data/parsed/`，便于人工核对与评测出题。

v2.1 还修正了 MinerU 的标题层级处理：过去所有 `#` 会被剥掉再按编号重新推断，
现在直接沿用 MinerU 的原生 Markdown 层级。这样「产品简介」这类**无编号标题**
也能被 `best_practice` 策略识别，不会退化成正文。

## 5. 扩展一种新策略

以新增语义切分为例，只需两步，**不需要修改工厂或流水线**：

```python
# src/shopkeeper_brain/chunking/semantic.py
from shopkeeper_brain.chunking.base import BaseChunker
from shopkeeper_brain.chunking.registry import register_chunker
from shopkeeper_brain.config.settings import Settings


class SemanticChunker(BaseChunker):
    def chunk(self, document, metadata):
        ...


@register_chunker("semantic")
def _build_semantic_chunker(settings: Settings) -> SemanticChunker:
    return SemanticChunker(model=settings.embedding_model)
```

然后在 `chunking/builtin.py` 增加一行导入，触发注册：

```python
from shopkeeper_brain.chunking import semantic  # noqa: F401
```

最后设置 `CHUNK_STRATEGY=semantic` 即可。若策略名写错，工厂会报出全部可选值。

## 6. 验证

```bash
# 只跑切片与解析相关单测
uv run pytest -q tests/unit/test_best_practice_chunking.py \
  tests/unit/test_chunk_registry.py \
  tests/unit/test_mineru_document_parser.py \
  tests/unit/test_chunking.py

# 全量回归：默认策略的行为断言全部保留
uv run pytest -q
```

测试覆盖：

- `best_practice`：标题路径、长度上限、重叠、短块合并、`part` 序号、页码映射、表格类型；
- 注册表：默认策略仍是 `RecursiveChunker`，且输出与直接构造完全一致；
- 自定义策略：注册后即可通过工厂装配；
- MinerU：解析委托、Markdown 落盘、缺少命令时报错、原生标题层级保留。

## 7. 已知差异与限制

- 参考脚本用 LangChain 的两个切分器；本项目原生实现同样的四步规则，原因是需要
  字符偏移来反查页码，同时避免为一种可选策略引入额外依赖。分隔符中的 Markdown
  语法项按正则解释，比参考脚本「写法像正则、实际按字面量匹配」更符合意图。
- `best_practice` 的 `chunk_size` 不是硬上限，短块合并可能略微超出。
- MinerU 首次安装需要 PyTorch 与版面模型，体积和启动成本明显高于 RapidOCR；
  只在需要表格/版面还原时启用。适配器面向 MinerU 4.x（`mineru-kit parse` +
  `middle_json`），2.x/3.x 的旧 CLI 参数不兼容。
- MinerU 4.x 依赖本地托管解析服务：未执行 `mineru server start` 或模型档位
  不匹配时，`mineru-kit parse` 会报 `No basic, standard, or advanced engine
  available`。
- 切换切片策略后必须重建索引（`--recreate`），否则同一文档的新旧切片会混在
  一起；`chunk_id` 由文档 ID + 序号生成，两套策略的序号不兼容。