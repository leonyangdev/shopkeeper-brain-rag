"""上下文质量评估（自修正闭环的判据）。

职责：给「这一轮检索到的上下文够不够回答」打一个 0~1 的分数，并给出
不达标的具体原因（原因会作为重试改写的提示）。

在分层中的位置：编排层 `orchestration/` 的判据模块，只依赖 `core/` 的
领域模型。它不调用 LLM。

设计要点：
- **为什么用确定性公式而不是「让 LLM 打分」**：判断「够不够」的次数等于
  重试次数加一。若用 LLM 当裁判，自修正的代价会翻倍（每轮多一次调用），
  而且同一份上下文两次打分可能不同 —— 报告里的「平均 LLM 调用次数」与
  「重试率」就失去可复现性。确定性公式的判据可以被单测覆盖，
  也能在报告里逐题解释「为什么这题重试了」。
- **分数由两部分构成，缺一不可**：
  1. `strength`：精排首条分数，衡量「最相关的那条到底有多相关」。
  2. `coverage`：查询词项在上下文中的覆盖率，衡量「问到的词有没有出现」。
     覆盖率按「连续汉字片段 / 型号串」为单位判定，而不是把滑动二元组当独立
     词项 —— 否则 `存怎` 这类跨词边界的伪词项会让正确答案也覆盖不全。
  只用 `strength` 会被精排的分数分布骗过 —— cross-encoder 对任何输入都会
  给出一个「相对最高」的分数；只用 `coverage` 则会被长上下文刷高 ——
  拼得越长越容易「碰巧覆盖」。两者加权后，任何一项塌掉都会拖低总分。
- **精排未生效时不使用 `strength`**：关闭精排时 `RetrievedChunk.score` 是
  RRF 分数（量纲为 1/(k+rank) 之和，通常 0.01~0.05），把它当 0~1 的置信度
  会让「精排关闭」被误判成「检索质量极差」，从而每一题都触发重试。
  这种情况下退化为只看 `coverage`，并在原因里说明判据不完整。
"""

import re
from dataclasses import dataclass

from shopkeeper_brain.core.retrieval import RetrievedChunk

# 中文按二元组切词：中文没有空格，单字覆盖率没有区分度（「的」「是」几乎
# 一定出现在上下文里），二元组能保留「内存」「量程」这类真正的检索词项。
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
# 型号、故障码、英文术语：字母数字连字符的组合，长度 >= 2 才算词项。
# `G540` / `UT196` / `Err-1` 是 exact_code 维度的核心，必须原样参与匹配。
_ALNUM_RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_.]*")

# 停用二元组：这些组合几乎出现在任何文档里，计入覆盖率只会虚高。
_STOP_BIGRAMS = frozenset(
    {
        "怎么",
        "什么",
        "如何",
        "为什",
        "么样",
        "哪些",
        "是否",
        "可以",
        "需要",
        "一下",
        "这个",
        "那个",
        "一个",
        "我们",
        "你们",
        "请问",
    }
)


@dataclass(frozen=True)
class ContextQuality:
    """一次质量评估的结果。

    Args:
        score: 0~1 的综合分数。
        passed: 是否达到阈值。
        strength: 精排首条分数；精排未生效时为 None。
        coverage: 查询词项覆盖率。
        reasons: 不达标原因。达标时为空元组。
    """

    score: float
    passed: bool
    strength: float | None
    coverage: float
    reasons: tuple[str, ...] = ()

    def as_hint(self) -> str:
        """把原因拼成一句可以塞进改写 Prompt 的提示。"""
        return "；".join(self.reasons)


def query_terms(question: str) -> tuple[str, ...]:
    """把问题切成用于覆盖率计算的词项（去重、保序）。

    为什么去重保序：覆盖率是「有多少词项出现过」，重复词项会重复计权，
    让「G540 G540 G540」这类重复提问得分虚高。

    Args:
        question: 用户问题。

    Returns:
        词项元组。空问题返回空元组。
    """
    terms: list[str] = []
    seen: set[str] = set()

    for token in _alnum_tokens(question):
        if token not in seen:
            seen.add(token)
            terms.append(token)

    for run in _cjk_runs(question):
        for index in range(len(run) - 1):
            token = run[index : index + 2]
            if token in _STOP_BIGRAMS or token in seen:
                continue
            seen.add(token)
            terms.append(token)

    return tuple(terms)


def query_units(question: str) -> tuple[tuple[str, ...], ...]:
    """把问题切成「判定单元」，每个单元内部是若干候选词项。

    为什么覆盖率要按单元而不是按词项算：中文没有分词器时，滑动二元组会
    产生 `存怎` 这种跨词边界的伪词项。若把它当成独立词项，正确答案
    （「G540 内存安装步骤」）也只能覆盖 2/4，覆盖率永远上不去，导致每道题
    都被判为「检索不达标」并反复重试。

    按单元判定后语义更接近人的判断：一个连续汉字片段只要有一个二元组命中
    就算「这个问题部分被覆盖」，型号这类字母数字串则必须整体出现。

    Args:
        question: 用户问题。

    Returns:
        单元元组。每个单元非空。
    """
    units: list[tuple[str, ...]] = []
    for token in _alnum_tokens(question):
        units.append((token,))
    for run in _cjk_runs(question):
        bigrams = tuple(
            run[index : index + 2]
            for index in range(len(run) - 1)
            if run[index : index + 2] not in _STOP_BIGRAMS
        )
        if bigrams:
            units.append(bigrams)
    return tuple(units)


def _alnum_tokens(text: str) -> tuple[str, ...]:
    """提取型号/故障码/英文术语。长度 1 的字符（如 `A`）没有区分度，丢弃。"""
    tokens: list[str] = []
    for match in _ALNUM_RUN.finditer(text):
        token = match.group().lower().rstrip("-_.")
        if len(token) >= 2:
            tokens.append(token)
    return tuple(tokens)


def _cjk_runs(text: str) -> tuple[str, ...]:
    """提取连续汉字片段。片段是「按词判定覆盖率」的最小单位。"""
    return tuple(match.group() for match in _CJK_RUN.finditer(text))


def answer_grounding_score(
    answer_text: str,
    contexts: tuple[RetrievedChunk, ...],
) -> float:
    """答案词项在上下文中的重合度，用于诊断「答案是否脱离资料」。

    为什么用词项重合度而不是让 LLM 判断：这一步发生在答案已经流式输出之后，
    任何「发现不实就重答」的做法都会让用户看到前后矛盾的文本（流协议没有
    「删除已发送内容」的帧）。因此这里只做诊断并记入轨迹，把结论留给评测。

    Args:
        answer_text: 答案正文。
        contexts: 送进 Prompt 的上下文。

    Returns:
        0~1 的重合度。答案或上下文为空时返回 0。
    """
    if not answer_text.strip() or not contexts:
        return 0.0
    terms = query_terms(answer_text)
    if not terms:
        return 0.0
    corpus = "\n".join(chunk.text for chunk in contexts).lower()
    hits = sum(1 for term in terms if term in corpus)
    return round(hits / len(terms), 4)


class ContextQualityEvaluator:
    """基于「精排强度 + 词项覆盖率」的确定性质量评估。"""

    # 权重固定为 0.6 / 0.4：精排分数是 cross-encoder 对「问题-段落」相关性
    # 的直接判断，比字符串覆盖率更接近「能不能回答」；覆盖率作为兜底，
    # 防止「分数高但问的型号根本没出现」这种典型误判。
    STRENGTH_WEIGHT = 0.6
    COVERAGE_WEIGHT = 0.4

    def __init__(
        self,
        *,
        threshold: float,
        min_strength: float,
        min_coverage: float,
    ) -> None:
        """初始化。

        Args:
            threshold: 综合分数阈值，低于它判定不达标。
            min_strength: 精排首条分数的最低要求。即使综合分够，
                首条证据过弱也说明「没有一段真正相关」，应当重试。
            min_coverage: 词项覆盖率的最低要求。型号/术语一点没出现，
                说明这一轮查询打偏了 —— 这是要求重写查询的最强信号。

        三个阈值都从 `settings.py` 传入，不在代码里硬编码：不同语料下
        精排分数的分布不同，换语料时只需要改配置。
        """
        self._threshold = threshold
        self._min_strength = min_strength
        self._min_coverage = min_coverage

    def evaluate(
        self,
        question: str,
        contexts: tuple[RetrievedChunk, ...],
        *,
        rerank_applied: bool,
    ) -> ContextQuality:
        """评估上下文质量。

        Args:
            question: 用户原始问题。
            contexts: 送进 Prompt 的切片。
            rerank_applied: 精排是否生效，决定 `strength` 是否可用。

        Returns:
            评估结果。`contexts` 为空时直接判定不达标 —— 没有证据就没有
            可评估的对象，任何分数都是编造的。
        """
        if not contexts:
            return ContextQuality(
                score=0.0,
                passed=False,
                strength=None,
                coverage=0.0,
                reasons=("本轮没有任何上下文",),
            )

        units = query_units(question)
        corpus = "\n".join(chunk.text for chunk in contexts).lower()
        covered = 0
        missing: list[str] = []
        for unit in units:
            if any(term in corpus for term in unit):
                covered += 1
            elif len(missing) < 5:
                # 提示里只给该单元的首个词项：整串二元组读起来像噪声，
                # 反而让模型抓不住「到底缺哪个型号/术语」。
                missing.append(unit[0])
        coverage = covered / len(units) if units else 0.0

        strength = contexts[0].score if rerank_applied else None
        if strength is None:
            score = coverage
        else:
            score = self.STRENGTH_WEIGHT * strength + self.COVERAGE_WEIGHT * coverage

        reasons: list[str] = []
        if coverage < self._min_coverage:
            reasons.append(
                f"查询词项覆盖率 {coverage:.2f} 低于 {self._min_coverage:.2f}"
                f"（未命中：{'、'.join(missing) or '无'}）"
            )
        if strength is not None and strength < self._min_strength:
            reasons.append(f"精排首条分数 {strength:.2f} 低于 {self._min_strength:.2f}")
        if score < self._threshold:
            reasons.append(f"综合质量分 {score:.2f} 低于阈值 {self._threshold:.2f}")

        return ContextQuality(
            score=round(score, 4),
            passed=not reasons,
            strength=strength,
            coverage=round(coverage, 4),
            reasons=tuple(reasons),
        )
