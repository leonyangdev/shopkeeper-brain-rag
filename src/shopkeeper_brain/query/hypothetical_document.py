"""假设性文档生成（HyDE）。

职责：先让 LLM 写一段「说明书里可能长这样」的假设性段落，再用它去检索。

在分层中的位置：能力层 query 的具体实现，实现
`BaseHypotheticalDocumentGenerator` 契约。

设计要点：
- **为什么 HyDE 能提升召回**：用户问题是疑问句（「怎么把配置另存成文件？」），
  真实切片是陈述句（「单击<备份配置>按钮，将备份设备的配置文件」）。
  两者在向量空间里有天然距离。让 LLM 先写一段陈述式文档，查询向量会更靠近
  真实切片。它不是「让模型先答题」，而是「把问句翻译成文档的说话方式」。
- **为什么禁止编造具体型号/数值**：HyDE 的假设内容会参与向量计算。若它编造
  一个不存在的型号，召回会被拉向错误设备，`exact_code` 维度反而退化。
- **为什么失败回退原始问题**：与查询改写相同，HyDE 是增强而非依赖。
- **为什么温度固定为 0**：HyDE 的输出直接参与向量召回，采样温度会让同一道
  评测题两次生成不同段落，指标差异无法归因到 HyDE 本身。可复现优先于
  多样性；若观察到模型复读问题，应先改 Prompt，而不是用温度掩盖。
"""

from shopkeeper_brain.exceptions import GenerationError
from shopkeeper_brain.generation.base import BaseLLM, LLMMessage
from shopkeeper_brain.query.base import BaseHypotheticalDocumentGenerator
from shopkeeper_brain.query.cleanup import clean_single_block
from shopkeeper_brain.query.prompts import build_hyde_messages
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class HypotheticalDocumentGenerator(BaseHypotheticalDocumentGenerator):
    """基于 LLM 的假设性文档生成器。"""

    def __init__(
        self,
        llm: BaseLLM,
        *,
        max_tokens: int = 512,
    ) -> None:
        """初始化。

        Args:
            llm: 大模型客户端。
            max_tokens: 输出上限。假设文档需要 150~250 字，512 足够。
        """
        self._llm = llm
        self._max_tokens = max_tokens

    def generate(self, question: str) -> str:
        """生成假设性文档。

        Args:
            question: 用户原始问题。空白问题直接原样返回。

        Returns:
            假设性段落。LLM 调用失败、输出过短或清洗后为空时，
            回退到原始问题。
        """
        if not question.strip():
            return question

        messages = [
            LLMMessage(role=role, content=content)
            for role, content in build_hyde_messages(question)
        ]
        try:
            raw = self._llm.chat(
                messages,
                temperature=0.0,
                max_tokens=self._max_tokens,
            )
        except GenerationError as error:
            logger.warning(
                "HyDE 生成失败，回退原始问题",
                error=str(error),
                question_length=len(question),
            )
            return question

        document = clean_single_block(
            raw,
            max_chars=600,
            first_line_only=False,
        )
        # 过短的输出通常是模型只回了一个「无法回答」或空段落，没有检索价值。
        if len(document) < 20:
            logger.warning(
                "HyDE 输出过短，回退原始问题",
                output_length=len(document),
            )
            return question
        logger.debug(
            "HyDE 生成完成",
            question_length=len(question),
            document_length=len(document),
            document=document,
        )
        return document
