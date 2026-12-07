"""基于 litellm 的统一 LLM 客户端。

职责：用一套调用方式对接 DeepSeek / Qwen 等云端 API。

在分层中的位置：能力层 generation 的具体实现，实现 `BaseLLM` 契约。

设计要点：
- **为什么用 litellm 而不是分别接各家 SDK**：不同厂商的鉴权、base_url、
  重试与错误码各不相同。自建多厂商适配层是重复劳动，而且容易在「换模型
  做对比实验」时引入调用方式差异，污染实验结论。litellm 把差异收敛成
  统一的 `model` 字符串。
- **为什么模型名要拼 provider 前缀**：`deepseek-chat` 这个名字在多个厂商
  都存在，单独传给 litellm 无法判断该走哪个适配器。`provider/model` 明确
  无歧义；若配置里已经带了前缀则不重复拼接。
- **为什么延迟导入 litellm**：litellm 会在导入时注册大量 provider 适配器，
  纯逻辑单测与参数校验场景不应付出这份开销。只在真正调用模型时导入。
"""

import importlib
import logging
import os
from collections.abc import Iterator

from shopkeeper_brain.exceptions import GenerationError
from shopkeeper_brain.generation.base import BaseLLM, LLMMessage
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class LiteLLMClient(BaseLLM):
    """litellm 客户端封装。"""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        api_key: str,
        base_url: str = "",
        temperature: float = 0.1,
        max_tokens: int | None = None,
        timeout_seconds: float = 60.0,
        enable_thinking: bool = True,
    ) -> None:
        """初始化。

        Args:
            provider: 厂商标识，如 `deepseek`、`dashscope`、`openai`。
            model: 模型名。可带 provider 前缀（如 `deepseek/deepseek-chat`），
                不带时自动补 `provider/`。
            api_key: API 密钥。为空时交给 litellm 从环境变量读取。
            base_url: 自定义 API 基地址。为空时使用 litellm 内置默认值。
            temperature: 默认采样温度。低温度让答案更稳定，便于评测复现。
            max_tokens: 默认输出上限。为 None 时由服务端决定。
            timeout_seconds: 单次请求超时时间。
            enable_thinking: 是否允许模型进入思考模式。推理模型的思考
                token 计入 max_tokens，关闭后同一请求耗时可降一半以上。
        """
        self._provider = provider
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._enable_thinking = enable_thinking
        self._module: object | None = None

    def _ensure_module(self) -> object:
        """按需导入 litellm。

        为什么不在模块顶部 import：litellm 会注册所有 provider 适配器，
        纯逻辑单测、配置校验、甚至只跑检索评测的进程都不需要这份开销。
        延迟到第一次真正调用时再导入。
        """
        if self._module is None:
            # litellm 启动时会去 GitHub 拉取「模型价格表」，网络受限时每次
            # 调用都要等一次超时（本地实测多花 5 秒）。项目只关心调用结果，
            # 不需要远程价格表，强制使用随包分发的本地备份。
            os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
            module = importlib.import_module("litellm")
            module.suppress_debug_info = True
            # litellm 的 INFO 日志会直接打到 stdout，与 CLI 输出混在一起。
            # 本项目自己的 structlog 已经记录了模型、耗时与 token 用量，
            # 这里只需要保留它的警告与错误。
            logging.getLogger("LiteLLM").setLevel(logging.WARNING)
            logging.getLogger("litellm").setLevel(logging.WARNING)
            self._module = module
        return self._module

    @property
    def model_name(self) -> str:
        """litellm 实际使用的模型标识。

        只有斜杠前的片段确实是 litellm 认识的 provider 时才视为「已带前缀」。
        不能仅凭「含斜杠」判断 —— 硅基流动等厂商的模型 ID 自带厂牌斜杠
        （如 `XingChenAGI/Xing4.1-Preview`），误判会让 litellm 把
        `XingChenAGI` 当成 provider 并报 `LLM Provider NOT provided`。
        """
        prefix, _, _ = self._model.partition("/")
        providers = set(getattr(self._ensure_module(), "provider_list", ()))
        if "/" in self._model and prefix in providers:
            return self._model
        return f"{self._provider}/{self._model}"

    def chat(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """调用 LLM 完成一次对话补全。"""
        kwargs = self._build_request_kwargs(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # DeepSeek 偶发返回空 content（不是异常），重试一次通常即可恢复。
        # 只对「空文本」重试，不对网络异常盲目重试 —— 鉴权失败重试三次
        # 只会让用户多等，不会改变结果。
        last_content: str | None = None
        for attempt in range(3):
            try:
                response = self._ensure_module().completion(**kwargs)
            except Exception as error:
                raise GenerationError(f"LLM 调用失败：{error}") from error

            try:
                content = response.choices[0].message.content
            except (AttributeError, IndexError, KeyError) as error:
                raise GenerationError(f"LLM 响应结构异常：{error}") from error

            if not isinstance(content, str):
                raise GenerationError(f"LLM 返回了非文本内容：{type(content).__name__}")
            last_content = content
            if content.strip():
                usage = getattr(response, "usage", None)
                logger.info(
                    "LLM 调用完成",
                    model=self.model_name,
                    attempt=attempt + 1,
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                )
                return content
            logger.warning("LLM 返回空文本，准备重试", attempt=attempt + 1)

        raise GenerationError(f"LLM 连续返回空文本：{last_content!r}")

    def stream_chat(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """流式调用 LLM，逐段产出文本。

        为什么流式不重试：重试意味着把已经推送给前端的片段作废。用户看到
        一段文字后突然重来，比直接报错更困惑。流式路径只在「一个片段都没
        产出」时抛错，由调用方决定是否提示用户重试。

        Args:
            messages: 消息列表。
            temperature: 采样温度。
            max_tokens: 输出上限。

        Yields:
            文本片段。

        Raises:
            GenerationError: 网络失败、鉴权失败或整段流为空。
        """
        kwargs = self._build_request_kwargs(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        kwargs["stream"] = True

        emitted = False
        try:
            response = self._ensure_module().completion(**kwargs)
            for chunk in response:
                delta = _extract_delta(chunk)
                if not delta:
                    continue
                emitted = True
                yield delta
        except Exception as error:
            raise GenerationError(f"LLM 流式调用失败：{error}") from error

        if not emitted:
            raise GenerationError("LLM 流式返回空文本")
        logger.info("LLM 流式调用完成", model=self.model_name)

    def _build_request_kwargs(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float | None,
        max_tokens: int | None,
    ) -> dict[str, object]:
        """构造 litellm 请求参数。

        同步与流式共用同一份参数拼装逻辑，避免两条路径在模型名、超时或
        max_tokens 上出现偏差 —— 这类偏差会表现为「流式答得不一样」，
        很难联想到是参数不一致。
        """
        if not messages:
            raise GenerationError("消息列表为空，无法调用 LLM")

        kwargs: dict[str, object] = {
            "model": self.model_name,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            "temperature": temperature
            if temperature is not None
            else self._temperature,
            "timeout": self._timeout_seconds,
        }
        resolved_max_tokens = max_tokens if max_tokens is not None else self._max_tokens
        if resolved_max_tokens is not None:
            kwargs["max_tokens"] = resolved_max_tokens
        if self._api_key:
            kwargs["api_key"] = self._api_key
        if self._base_url:
            kwargs["api_base"] = self._base_url
        if not self._enable_thinking:
            # 关闭思考模式。各厂商参数名不统一：Qwen/DeepSeek 系认
            # `enable_thinking`，星辰等只认 `thinking.type`。两个都传，
            # OpenAI 兼容服务会忽略不认识的字段，实测两种写法均生效。
            kwargs["extra_body"] = {
                "enable_thinking": False,
                "thinking": {"type": "disabled"},
            }
        return kwargs


def _extract_delta(chunk: object) -> str:
    """从 litellm 的流式响应块中取出文本增量。

    litellm 对不同厂商的流式响应做了统一，但首个块通常是 role 声明、
    末个块可能只带 finish_reason，两者的 content 都是 None。这里统一
    返回空字符串，让调用方只处理「有内容」的分支。
    """
    try:
        choices = chunk.choices
        if not choices:
            return ""
        content = choices[0].delta.content
    except (AttributeError, IndexError, KeyError):
        return ""
    return content if isinstance(content, str) else ""
