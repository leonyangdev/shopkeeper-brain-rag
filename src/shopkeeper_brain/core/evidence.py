"""手册问答的证据需求。

职责：把可识别的复合问题分成待查事实，并提供兼容 OCR 和表格标签的证据比对。
在分层中的位置：领域层纯逻辑，召回与精排共享同一份题意，避免两边寻找不同证据。
设计要点：采用领域规则以便复现。只有明确识别到两个不同需求才启动多跳处理。
"""

import re
import unicodedata
from dataclasses import dataclass
from html import unescape

_MODEL = re.compile(r"(?<![a-z0-9])[a-z]+(?:[ -]?\d)[a-z0-9+.-]*", re.I)
_CLAUSE = re.compile(r"[。！？!?；;，,、]+")


@dataclass(frozen=True)
class EvidenceHop:
    """一道子问题及其可在手册中核对的主题词。"""

    query: str
    terms: tuple[str, ...]
    relation_types: tuple[str, ...]
    model_terms: tuple[str, ...] = ()

    def matches(self, text: str) -> bool:
        """检验证据是否有该跳的主题词，避免把任意首名当成证据。"""
        normalized = evidence_text(text)
        return any(evidence_text(term) in normalized for term in self.terms)


@dataclass(frozen=True)
class EvidenceBudget:
    """候选扩展、补查和精排的上限，组合根由 Settings 注入。"""

    extra_per_hop: int
    hop_candidates: int
    iteration_candidates: int
    iteration_queries: int
    completion_seeds: int
    graph_weight: float


# 各类词是手册中可见的同义表达，查询词与原文词分开才能覆盖「导入电脑 / 发送」等差异。
_INTENTS = (
    (
        r"存储容量|保存\s*\d+\s*条|存储\s*\d+\s*条|能保存|容量",
        "型号 数据存储 存储容量",
        ("数据存储", "存储容量", "数据记录容量"),
        ("has_feature",),
    ),
    (
        r"导出|导入电脑|发送到电脑|发送至电脑",
        "读取已存记录并发送到电脑 导出状态",
        ("导出", "发送", "回读", "send", "recall"),
        ("has_feature", "applies_to", "solved_by"),
    ),
    (
        r"恢复出厂|还原出厂|出厂设置",
        "从管理界面走哪个菜单恢复出厂设置",
        ("恢复出厂", "出厂设置", "出厂值"),
        ("applies_to", "has_feature", "solved_by"),
    ),
    (
        r"子网|静态\s*(?:IP|地址)|掩码",
        "默认 IP 地址 默认网段 子网掩码 电脑静态地址",
        ("子网", "掩码", "ip地址"),
        ("has_feature", "applies_to"),
    ),
    (
        r"不进纸|不送入|故障|报错|失灵|不工作",
        "故障现象 原因 排障处理",
        ("故障", "原因", "不送入", "不进纸"),
        ("has_fault", "caused_by", "solved_by"),
    ),
    (
        r"清洁|怎么清|维修步骤|更换步骤",
        "清洁或维修的具体操作步骤",
        ("舱盖", "托板", "擦拭", "取出", "拧松", "湿抹布"),
        ("solved_by", "applies_to", "requires"),
    ),
    (
        r"哪类控制器|哪种控制器|哪台控制器|支持.{0,5}控制器",
        "支持的无线控制器及连接方式",
        ("只支持", "互通", "3g/4g", "兼容"),
        ("has_feature", "has_component"),
    ),
    (
        r"验收|验证|哪里看什么状态|如何确认.{0,5}连通",
        "验证是否连通 命令及连接状态",
        ("建连", "连通", "状态", "display", "r/m"),
        ("applies_to", "has_feature"),
    ),
)


def evidence_text(text: str) -> str:
    """规整单段文本，保留字母、数字和汉字用于核对原文。"""
    normalized = unicodedata.normalize("NFKC", unescape(re.sub(r"<[^<>]*>", "", text)))
    return "".join(
        character for character in normalized.casefold() if character.isalnum()
    )


def evidence_hops(question: str) -> tuple[EvidenceHop, ...]:
    """提取手册中可分别核验的证据需求，保留相关型号和题面细节。

    Args:
        question: 用户原始问题。

    Returns:
        按题面首次出现排序的子问题。仅识别到一个需求时仍返回它，供图路筛选使用。
    """
    models = tuple(dict.fromkeys(_MODEL.findall(question)))
    clauses = tuple(
        clause.strip() for clause in _CLAUSE.split(question) if clause.strip()
    )
    matched = []
    for pattern, intent, terms, relations in _INTENTS:
        position = re.search(pattern, question, re.I)
        if position:
            detail = next(
                (clause for clause in clauses if re.search(pattern, clause, re.I)), ""
            )
            matched.append(
                (
                    position.start(),
                    EvidenceHop(
                        f"{' '.join(models)} {intent} {detail}".strip(),
                        terms,
                        relations,
                        models,
                    ),
                )
            )
    return tuple(hop for _, hop in sorted(matched, key=lambda item: item[0]))
