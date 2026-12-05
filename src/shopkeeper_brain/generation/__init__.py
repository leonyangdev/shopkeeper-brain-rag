"""答案生成能力层。

职责：构造 Prompt、调用云端 LLM、把答案里的引用编号映射回切片元数据。

在分层中的位置：能力层 generation。编排层注入 `BaseLLM` 的实现，
本层不关心具体是 DeepSeek 还是 Qwen。
"""
