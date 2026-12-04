"""切片能力层。

职责：把解析后的 Markdown 切成适合检索的 chunk，并补齐结构元数据。

在分层中的位置：能力层 chunking。编排层只依赖 `base.py` 的抽象与
`factory.py` 的装配函数。
"""
