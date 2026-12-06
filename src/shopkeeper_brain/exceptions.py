"""项目自定义异常基类。

职责：为全项目提供统一的异常根，便于在 API 层用一处 `except ShopkeeperBrainError`
      兜住所有业务异常并转成统一的错误响应。

在分层中的位置：基础层。任何模块都可以继承，但都不应依赖具体业务模块。

设计要点：
- 不裸抛 `Exception`。裸抛会让调用方无法区分「业务可预期错误」与「程序 bug」，
  API 层也就无法决定该返回 4xx 还是 5xx。
- 异常消息面向使用者，因此可直接写中文。
"""


class ShopkeeperBrainError(Exception):
    """全项目异常根类。

    所有自定义异常都必须继承它，这样 API 层可以用一个 except 分支统一处理，
    同时把真正的程序缺陷（非本类）暴露成 500。
    """


class ConfigError(ShopkeeperBrainError):
    """配置错误。

    用于「代码没问题，但配置组合不自洽」的场景，例如所有召回开关都被关闭。
    这类错误应在启动或首次调用时立刻抛出，而不是静默返回空结果 ——
    静默失败会让人误以为是检索效果差，排查成本极高。
    """


class ParsingError(ShopkeeperBrainError):
    """文档解析失败。

    单份文档解析失败不应中断整批索引，调用方捕获后可记录并跳过。
    """


class EmbeddingError(ShopkeeperBrainError):
    """向量化失败（模型缺失、显存不足、推理异常）。"""


class StorageError(ShopkeeperBrainError):
    """存储层错误（Milvus / Neo4j 连接、写入、查询失败）。"""


class RetrievalError(ShopkeeperBrainError):
    """检索阶段错误。"""


class ConversationError(ShopkeeperBrainError):
    """对话记录存储错误（PostgreSQL 连接、建表、读写失败）。

    单独一类而不是复用 `StorageError`：向量库挂了检索就不可用，是致命依赖；
    对话库挂了只影响历史记录的读写，问答本身仍能继续。把两者分开，API
    层才能给出「对话记录暂时不可用」这种精确提示。
    """


class RerankError(ShopkeeperBrainError):
    """精排阶段错误（模型缺失、推理异常等）。"""


class GenerationError(ShopkeeperBrainError):
    """答案生成阶段错误（LLM 调用失败、响应无法解析等）。"""


class EvaluationError(ShopkeeperBrainError):
    """评测集或评测流程错误。

    例如题目数量与维度分布不符、标注缺失、报告字段不完整。
    这类错误必须在跑指标之前暴露 —— 用错尺子量出来的数字比没有数字更危险。
    """
