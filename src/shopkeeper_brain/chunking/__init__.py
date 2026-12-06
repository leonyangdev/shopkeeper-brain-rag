"""切片能力层。

职责：把解析后的 Markdown 切成适合检索的 chunk，并补齐结构元数据。

在分层中的位置：能力层 chunking。编排层只依赖 `base.py` 的抽象与
`factory.py` 的装配函数。

设计要点：
- 本包采用「策略接口 + 注册表 + 工厂」的可插拔结构。策略通过
  `@register_chunker` 注册，工厂按 `CHUNK_STRATEGY` 查表装配，
  新增策略不需要改流水线。
- 下面两行导入的唯一目的是触发 `builtin.py` 的注册副作用。删除它们会
  导致 `CHUNK_STRATEGY=recursive` 找不到构造函数 —— 这是有意设计的：
  注册必须发生在任何装配调用之前。
"""

from shopkeeper_brain.chunking import builtin as _builtin  # noqa: F401
