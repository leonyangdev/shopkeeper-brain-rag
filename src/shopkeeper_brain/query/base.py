"""查询理解抽象契约。

职责：定义「把用户问题改写成更适合检索的文本」与「生成假设性文档」两个接口。

在分层中的位置：能力层 query 的抽象部分。编排层只依赖本文件。

设计要点：
- **为什么改写与 HyDE 分成两个契约**：它们解决的是不同问题。改写是
  「保留问题、补全约束」，输出仍是一个短查询；HyDE 是「先写一段可能
  包含答案的文档」，输出是长文本，用于向量召回。合并成一个接口会让
  编排层难以分别开关，也无法做 E/F 平行对照。
- **为什么接口只返回字符串**：查询理解的产物就是一段用于检索的文本。
  模型、耗时、原始输出等调试信息由实现自己写日志，不进入领域模型，
  避免把「怎么生成」泄漏到编排层。
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence


class BaseQueryRewriter(ABC):
    """查询改写契约。"""

    @abstractmethod
    def rewrite(self, question: str) -> str:
        """把用户问题改写成更适合检索的查询。

        Args:
            question: 用户原始问题。

        Returns:
            改写后的查询。实现必须在失败时回退到原始问题，
            保证开关开启不会让系统不可用。
        """

    def rewrite_with_context(
        self,
        question: str,
        *,
        history: Sequence[dict[str, str]] = (),
        hint: str = "",
    ) -> str:
        """带多轮历史与失败提示的改写。

        为什么提供默认实现而不是再加一个抽象方法：阶段 6 之前的所有实现
        （与测试替身）都只实现了 `rewrite`。若把它变成抽象方法，既有实现
        会立刻不可实例化，而它们的语义并没有变化。默认实现转调 `rewrite`
        保证兼容，需要利用历史与提示的实现再覆写。

        为什么需要历史和提示：追问（「那它的内存呢？」）必须靠历史补全主语；
        重试改写必须知道「上一轮为什么不合格」，否则只会把同一个查询
        再检索一遍，白白多花一次 LLM 调用。

        Args:
            question: 用户原始问题。
            history: 多轮历史，`{"role": "user"/"assistant", "content": ...}`。
            hint: 上一轮检索不合格的原因，首轮为空字符串。

        Returns:
            改写后的查询。实现必须在失败时回退到原始问题。
        """
        return self.rewrite(question)


class BaseHypotheticalDocumentGenerator(ABC):
    """假设性文档生成（HyDE）契约。"""

    @abstractmethod
    def generate(self, question: str) -> str:
        """生成一段可能包含答案的假设性文档。

        Args:
            question: 用户原始问题。

        Returns:
            用于向量召回的假设性段落。实现必须在失败时回退到原始问题。
        """
