"""答案生成器。

职责：组织 Prompt → 调用 LLM → 识别拒答 → 构建结构化引用，产出一份 `Answer`。

在分层中的位置：能力层 generation 的编排模块。它只依赖 `BaseLLM` 契约与
引用/引用映射工具，不认识具体厂商，也不访问向量库。

设计要点：
- **拒答在生成器内判定，而不是交给调用方看文本**：`out_of_scope` 题目要求
  「全部拒答」。若把判定散落在脚本与 API 层，两处逻辑迟早不一致。
  收敛到生成器后，所有入口拿到的都是带 `AnswerStatus.REFUSED` 的对象。
- **没有召回结果时直接拒答，不调用 LLM**：问题不在资料范围内时，调用 LLM
  只会增加成本与幻觉概率。空上下文已经是确定性的「无依据」信号。
- **越界引用记录告警但不篡改答案**：模型引用了不存在的编号，说明答案可能
  不可信。直接删掉标记会让正文读起来像没引用，反而掩盖问题；保留原文并
  在日志中告警，便于评测时统计「幻觉引用率」。
"""

from collections.abc import Iterator
from dataclasses import dataclass

from shopkeeper_brain.core.answer import Answer
from shopkeeper_brain.core.enums import AnswerStatus
from shopkeeper_brain.core.retrieval import RetrievedChunk
from shopkeeper_brain.exceptions import GenerationError
from shopkeeper_brain.generation.base import BaseLLM, LLMMessage
from shopkeeper_brain.generation.citation import CitationBuilder, CitationBuildResult
from shopkeeper_brain.generation.prompts import (
    REFUSAL_ANSWER,
    REFUSAL_MARKER,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from shopkeeper_brain.utils.logging import get_logger, get_trace_id

logger = get_logger(__name__)


@dataclass(frozen=True)
class AnswerTextDelta:
    """流式生成过程中的一段文本增量。

    它不是最终答案的一部分，而是「已经可以展示给用户」的片段。
    调用方只负责转发，不应基于单个片段做拒答或引用判断 ——
    拒答标记可能跨片段出现，引用编号也可能被切成两段。
    """

    text: str


@dataclass(frozen=True)
class AnswerFinished:
    """流式生成结束，携带完整答案对象。

    只有到了这一步才具备引用、拒答状态与可校验的正文。API 层据此发出
    引用数据部件与结束帧；前端不能用之前收到的片段自行拼接最终答案。
    """

    answer: Answer


class AnswerGenerator:
    """基于检索上下文的答案生成器。"""

    def __init__(
        self,
        llm: BaseLLM,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        citation_builder: CitationBuilder | None = None,
    ) -> None:
        """初始化。

        Args:
            llm: 大模型客户端。
            temperature: 采样温度。省略时用客户端默认值。
            max_tokens: 输出上限。省略时用客户端默认值。
            citation_builder: 引用映射器。默认新建一个，测试可注入替身。
        """
        self._llm = llm
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._citation_builder = citation_builder or CitationBuilder()

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        *,
        trace_id: str = "",
    ) -> Answer:
        """生成带引用的答案。

        Args:
            question: 用户问题。
            chunks: 检索到的参考资料。空列表会直接拒答。
            trace_id: 追踪 ID。省略时读取当前上下文中的 trace_id。

        Returns:
            答案对象。资料不足或模型拒答时 `status` 为 REFUSED。

        Raises:
            GenerationError: LLM 调用失败或返回空文本。
        """
        resolved_trace_id = trace_id or get_trace_id()

        if not chunks:
            logger.info("无召回结果，直接拒答", question_length=len(question))
            return Answer(
                text=REFUSAL_ANSWER,
                status=AnswerStatus.REFUSED,
                refused_reason="检索未返回任何相关切片",
                trace_id=resolved_trace_id,
            )

        messages = self._build_messages(question, chunks)
        raw_text = self._llm.chat(
            messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        text = raw_text.strip()
        if not text:
            raise GenerationError("LLM 返回了空文本")

        if REFUSAL_MARKER in text:
            logger.info(
                "模型判断资料不足，转为拒答",
                chunk_count=len(chunks),
                trace_id=resolved_trace_id,
            )
            return Answer(
                text=REFUSAL_ANSWER,
                status=AnswerStatus.REFUSED,
                refused_reason="模型判断参考资料不足以回答",
                trace_id=resolved_trace_id,
            )

        result = self._citation_builder.build(text, chunks)
        self._log_citation_problems(text, result, resolved_trace_id)
        return Answer(
            text=text,
            citations=result.citations,
            status=AnswerStatus.ANSWERED,
            trace_id=resolved_trace_id,
        )

    def stream_generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        *,
        trace_id: str = "",
    ) -> Iterator[AnswerTextDelta | AnswerFinished]:
        """流式生成带引用的答案。

        与 `generate` 的差异：
        - 文本边生成边产出，用户不用等到整段答案完成；
        - 引用与拒答状态只能在流结束后确定，因此通过 `AnswerFinished` 一次性给出。

        为什么拒答标记要「扣留尾部」再判断：模型可能把
        `INSUFFICIENT_EVIDENCE` 拆成多个 token 流出。若逐片段直接转发，
        用户会看到半个内部标记。这里始终保留标记长度减一的尾部字符，
        确认不是标记后再放出，代价只是十几个字符的延迟。

        为什么标记出现后无法撤回已输出内容：流式协议没有「删除已发送文本」
        这类帧。发现标记时把最终答案标记为 REFUSED，并让前端用拒答提示
        覆盖展示，比假装成功更诚实。

        Args:
            question: 用户问题。
            chunks: 检索到的参考资料。空列表会直接拒答。
            trace_id: 追踪 ID。省略时读取当前上下文中的 trace_id。

        Yields:
            `AnswerTextDelta` 与最后一个 `AnswerFinished`。

        Raises:
            GenerationError: LLM 调用失败或整段流为空。
        """
        resolved_trace_id = trace_id or get_trace_id()

        if not chunks:
            logger.info("无召回结果，直接拒答", question_length=len(question))
            answer = Answer(
                text=REFUSAL_ANSWER,
                status=AnswerStatus.REFUSED,
                refused_reason="检索未返回任何相关切片",
                trace_id=resolved_trace_id,
            )
            yield AnswerTextDelta(REFUSAL_ANSWER)
            yield AnswerFinished(answer)
            return

        messages = self._build_messages(question, chunks)
        emitted: list[str] = []
        withheld = ""
        refusal_detected = False

        for delta in self._llm.stream_chat(
            messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        ):
            if not delta:
                continue
            withheld += delta
            if REFUSAL_MARKER in withheld:
                refusal_detected = True
                break
            safe_length = len(withheld) - (len(REFUSAL_MARKER) - 1)
            if safe_length <= 0:
                continue
            safe = withheld[:safe_length]
            withheld = withheld[safe_length:]
            emitted.append(safe)
            yield AnswerTextDelta(safe)

        if refusal_detected:
            logger.info(
                "模型判断资料不足，转为拒答",
                chunk_count=len(chunks),
                trace_id=resolved_trace_id,
            )
            answer = Answer(
                text=REFUSAL_ANSWER,
                status=AnswerStatus.REFUSED,
                refused_reason="模型判断参考资料不足以回答",
                trace_id=resolved_trace_id,
            )
            # 已流出的片段无法撤回。把拒答文案作为最后一段补发，前端根据
            # AnswerFinished 中的 status 用提示条覆盖展示。
            yield AnswerTextDelta(REFUSAL_ANSWER)
            yield AnswerFinished(answer)
            return

        if withheld:
            emitted.append(withheld)
            yield AnswerTextDelta(withheld)

        text = "".join(emitted).strip()
        if not text:
            raise GenerationError("LLM 返回了空文本")

        result = self._citation_builder.build(text, chunks)
        self._log_citation_problems(text, result, resolved_trace_id)
        yield AnswerFinished(
            Answer(
                text=text,
                citations=result.citations,
                status=AnswerStatus.ANSWERED,
                trace_id=resolved_trace_id,
            )
        )

    @staticmethod
    def _build_messages(
        question: str,
        chunks: list[RetrievedChunk],
    ) -> list[LLMMessage]:
        """构造系统消息与用户消息。

        同步与流式共用，避免两条路径的 Prompt 在后续调整时不小心分叉 ——
        一旦分叉，评测看到的答案与前端看到的答案就不是同一个模型行为了。
        """
        return [
            LLMMessage(role="system", content=SYSTEM_PROMPT),
            LLMMessage(role="user", content=build_user_prompt(question, chunks)),
        ]

    @staticmethod
    def _log_citation_problems(
        text: str,
        result: CitationBuildResult,
        trace_id: str,
    ) -> None:
        """记录引用异常。

        越界编号意味着答案引用了不存在的资料，是幻觉的强信号，
        因此用 warning 级别，便于评测脚本与日志系统单独筛出。
        """
        if result.invalid_indices:
            logger.warning(
                "答案引用了不存在的资料编号",
                invalid=sorted(result.invalid_indices),
                chunk_count=len(result.citations) + len(result.unused_indices),
                trace_id=trace_id,
            )
        if not result.citations and "[" in text:
            # 有方括号但没有一条能映射上，通常是模型把 Markdown 语法
            # 与引用语法混用了，记录后由 Answer.validate_citations 再校验。
            logger.warning("答案含方括号但没有任何有效引用", trace_id=trace_id)
