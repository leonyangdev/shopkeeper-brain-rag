"""LLM 调用抽象契约。

职责：定义与「一次对话补全」相关的最小接口，隔离具体厂商 SDK。

在分层中的位置：能力层 generation 的抽象部分。编排层与测试只依赖本文件。

设计要点：
- **为什么用消息列表而不是 `(system, user)` 两个字符串**：阶段 6 的自修正
  与多轮对话需要携带历史 assistant 消息；若现在把接口设计成两个字符串，
  后续要么改签名，要么在调用方手工拼字符串，都会污染业务代码。
- **为什么 `chat` 返回纯字符串**：阶段 2 只需要最终文本。流式、token 用量、
  工具调用等能力属于后续阶段，提前建模会让当前实现背上用不到的复杂度。
  需要时新增方法而不是改这个方法，避免所有调用点跟着改。
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

LLMRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class LLMMessage:
    """一条对话消息。

    Args:
        role: 角色。system 放规则，user 放问题与上下文，assistant 放历史回答。
        content: 消息正文。
    """

    role: LLMRole
    content: str


class BaseLLM(ABC):
    """大模型调用契约。"""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """模型标识，用于日志与报告。"""

    @abstractmethod
    def chat(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """执行一次对话补全。

        Args:
            messages: 消息列表，最后一条通常是 user。
            temperature: 采样温度。省略时使用客户端默认值。
            max_tokens: 输出上限。省略时使用客户端默认值。

        Returns:
            模型返回的纯文本。

        Raises:
            GenerationError: 网络失败、鉴权失败、响应为空等。
        """

    def stream_chat(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """流式执行一次对话补全，逐段产出文本。

        默认实现退化为「调用 `chat` 后一次性产出完整文本」。这样所有只实现
        `chat` 的替身（单测、离线模型）无需改动就能被流式链路使用；
        真正支持流式的客户端覆盖本方法即可获得逐 token 输出。

        为什么不做成抽象方法：阶段 4 之前的所有实现都只需要 `chat`。
        把它设成抽象方法会强迫每个已有实现（包括测试替身）补一个空壳，
        属于为接口完整性付出无收益的改动。

        Args:
            messages: 消息列表，最后一条通常是 user。
            temperature: 采样温度。省略时使用客户端默认值。
            max_tokens: 输出上限。省略时使用客户端默认值。

        Yields:
            文本片段。调用方需要自行拼接成完整答案。

        Raises:
            GenerationError: 调用失败或返回空文本。
        """
        yield self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
