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

        messages = [
            LLMMessage(role="system", content=SYSTEM_PROMPT),
            LLMMessage(role="user", content=build_user_prompt(question, chunks)),
        ]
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
