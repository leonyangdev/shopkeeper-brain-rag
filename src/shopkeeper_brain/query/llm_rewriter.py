"""基于 LLM 的查询改写。

职责：用云端 LLM 补全问题中的型号、同义术语与省略约束，产出更适合检索的查询。

在分层中的位置：能力层 query 的具体实现，实现 `BaseQueryRewriter` 契约。

设计要点：
- **为什么针对 6 组同质文档做型号消歧**：G540 / S520 Gen2 / S540 共用一份
  内容完全相同的说明书。用户问「G540 怎么加内存」时，若查询里没有把
  「G540」与「内存安装」绑定，稠密召回可能返回 S540 的段落；改写补全
  型号与部件名后，稀疏召回的精确词项匹配能显著提高命中率。
- **为什么失败必须回退到原始问题**：查询改写是增强而非依赖。LLM 超时、
  返回空文本或格式异常时，继续用原问题检索，系统仍然可用；如果抛错，
  一个可选的增强项就会拖垮整个问答链路。
- **为什么温度固定为 0**：改写需要可复现。同样的评测题两次跑出不同查询，
  指标差异就无法归因到改写本身。
"""

from shopkeeper_brain.exceptions import GenerationError
from shopkeeper_brain.generation.base import BaseLLM, LLMMessage
from shopkeeper_brain.query.base import BaseQueryRewriter
from shopkeeper_brain.query.cleanup import clean_single_block
from shopkeeper_brain.query.prompts import build_rewrite_messages
from shopkeeper_brain.utils.logging import get_logger

logger = get_logger(__name__)


class LLMQueryRewriter(BaseQueryRewriter):
    """基于 LLM 的查询改写器。"""

    def __init__(
        self,
        llm: BaseLLM,
        *,
        max_tokens: int = 512,
    ) -> None:
        """初始化。

        Args:
            llm: 大模型客户端。
            max_tokens: 输出上限。DeepSeek 的 flash 系列会先输出推理内容，
                上限过小会导致正文为空。
        """
        self._llm = llm
        self._max_tokens = max_tokens

    def rewrite(self, question: str) -> str:
        """改写用户问题。

        Args:
            question: 用户原始问题。空白问题直接原样返回。

        Returns:
            改写后的查询。LLM 调用失败、输出为空或清洗后为空时，
            回退到原始问题。
        """
        if not question.strip():
            return question

        messages = [
            LLMMessage(role=role, content=content)
            for role, content in build_rewrite_messages(question)
        ]
        try:
            raw = self._llm.chat(
                messages,
                temperature=0.0,
                max_tokens=self._max_tokens,
            )
        except GenerationError as error:
            logger.warning(
                "查询改写失败，回退原始问题",
                error=str(error),
                question_length=len(question),
            )
            return question

        rewritten = clean_single_block(raw, max_chars=300)
        if not rewritten:
            logger.warning("查询改写结果为空，回退原始问题")
            return question
        logger.debug(
            "查询改写完成",
            original_length=len(question),
            rewritten_length=len(rewritten),
            rewritten=rewritten,
        )
        return rewritten
