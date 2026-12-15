"""消融实验开关配置。

职责：集中定义「哪项技术当前开启」的开关集合，并保证开关组合可复现。

在分层中的位置：领域层 core/。它是值对象，被编排层持有并据此决定走哪些步骤。

设计要点：
- 为什么需要消融：项目要验证每项技术的独立价值。若把「多路召回 + 融合 + 精排」
  一次性全打开，只能证明「整体有效」，无法证明「哪一项真的有用」。
  消融实验每组只比上一组多开一项技术，指标差异才能直接归因。
- 为什么开关放在编排层：能力层（如稠密召回实现）不应知道自己被控制。
  若在算法里写 `if settings.enable_rerank`，新增一种技术就要改动所有调用点，
  且无法单测「开关关闭时的降级路径」。开关收敛在编排层，能力层只被选择、不被判断。
- 为什么必须能算指纹：评测报告若没有记录开关快照，两次指标差异就无法判断
  来自算法改动还是配置改动 —— 那样的报告没有决策价值。
"""

import hashlib
import json
from dataclasses import dataclass, replace

from shopkeeper_brain.core.agentic import AgenticConfig
from shopkeeper_brain.core.enums import RecallSource
from shopkeeper_brain.exceptions import ConfigError

# 命令行与配置文件的短名 → 开关字段名。
# 提供短名是为了让实验命令好写：`--disable rerank` 比
# `--disable enable_rerank` 简短，也不容易写错。
SWITCH_ALIASES: dict[str, str] = {
    "query_rewrite": "enable_query_rewrite",
    "hypothetical_document": "enable_hypothetical_document",
    "dense": "enable_dense_recall",
    "sparse": "enable_sparse_recall",
    "graph": "enable_graph_recall",
    "fusion": "enable_fusion",
    "rerank": "enable_rerank",
    "self_correction": "enable_self_correction",
    "hop_aware_reranking": "enable_hop_aware_reranking",
    "graph_score_fusion": "enable_graph_score_fusion",
    "dynamic_top_k": "enable_dynamic_top_k",
    "iterative_retrieval": "enable_iterative_retrieval",
    "evidence_completion": "enable_evidence_completion",
    "product_scope": "enable_product_scope",
    "graph_coverage": "enable_graph_coverage",
    "contextual_reranking": "enable_contextual_reranking",
}


@dataclass(frozen=True)
class AblationConfig:
    """消融实验开关集合。

    每个字段独立控制一项技术，关闭后必须走明确降级路径而不是报错。

    Args:
        enable_query_rewrite: LLM 查询改写（型号消歧）。
            关闭后用原始 query，适合验证「改写是否只是把问题变长」。
        enable_hypothetical_document: 假设性文档生成（HyDE）。
            关闭后不生成假设答案，适合对比「改写 vs HyDE 哪个更值得」。
        enable_dense_recall: 稠密向量召回。
        enable_sparse_recall: 稀疏向量召回。
            对型号、故障码这类精确词最关键，关闭后 exact_code 维度会明显下降。
        enable_graph_recall: 知识图谱召回。阶段 5 前恒为 False。
        enable_fusion: 多路结果融合。
            关闭后按各路原始分数拼接，用于验证「融合是否真的优于简单拼接」。
        enable_rerank: cross-encoder 精排。
            关闭后走 NoopReranker 透传，用于验证「精排带来的指标提升是否值回延迟」。
        enable_self_correction: 自修正回环。阶段 6 前恒为 False。
        enable_hop_aware_reranking: 为各子问题选出证据，再补全局排序。
        enable_graph_score_fusion: 精排后融合有出处的图谱信号。
        enable_dynamic_top_k: 按子问题数量调整候选预算。
        enable_iterative_retrieval: 首轮存在证据缺口时做有界补查。
        enable_evidence_completion: 合并引用关系的证据或补齐表头等上下文。
        enable_product_scope: 问题明确指定型号时限定适用手册，关闭后保留跨型号排序。
        enable_graph_coverage: 用已核实的图实体选择互补原文，关闭后沿用原排序。
        enable_contextual_reranking: 给精排模型补充型号和章节，关闭后沿用原打分文本。
    """

    # ── 查询理解 ──
    enable_query_rewrite: bool = True
    enable_hypothetical_document: bool = False

    # ── 召回 ──
    enable_dense_recall: bool = True
    enable_sparse_recall: bool = True
    enable_graph_recall: bool = False

    # ── 后处理 ──
    enable_fusion: bool = True
    enable_rerank: bool = True

    # ── 编排 ──
    enable_self_correction: bool = False
    enable_hop_aware_reranking: bool = False
    enable_graph_score_fusion: bool = False
    enable_dynamic_top_k: bool = False
    enable_iterative_retrieval: bool = False
    enable_evidence_completion: bool = False
    # 保留手动构造基线时的旧行为。实际部署的推荐组合由 Settings 注入。
    enable_product_scope: bool = False
    enable_graph_coverage: bool = False
    enable_contextual_reranking: bool = False

    def enabled_recall_sources(self) -> list[RecallSource]:
        """当前开启的召回来源列表。

        编排层据此构造 RetrieverRegistry 的调用参数，避免在各处重复写
        `if config.enable_sparse_recall` 这样的判断。
        """
        sources: list[RecallSource] = []
        if self.enable_dense_recall:
            sources.append(RecallSource.DENSE)
        if self.enable_sparse_recall:
            sources.append(RecallSource.SPARSE)
        if self.enable_graph_recall:
            sources.append(RecallSource.GRAPH)
        return sources

    def ensure_valid(self) -> None:
        """校验开关组合是否自洽。

        全部召回都关闭时不可能返回任何结果。这种情况属于配置错误，
        必须立刻报错 —— 若静默返回空列表，会被误判成「检索效果差」，
        排查成本极高。

        Raises:
            ConfigError: 所有召回来源都被关闭。
        """
        if not self.enabled_recall_sources():
            raise ConfigError(
                "所有召回来源均已关闭，无法检索。"
                "请至少开启 enable_dense_recall / enable_sparse_recall / "
                "enable_graph_recall 中的一项。"
            )

    def with_overrides(
        self,
        enable: tuple[str, ...] = (),
        disable: tuple[str, ...] = (),
    ) -> "AblationConfig":
        """返回应用了命令行覆盖后的新配置。

        不原地修改（frozen 保证不可变），而是返回新实例。
        这样一次实验的开关组合不会污染下一次实验。

        Args:
            enable: 要开启的开关短名，如 `("hypothetical_document",)`。
            disable: 要关闭的开关短名，如 `("rerank",)`。

        Returns:
            覆盖后的新配置。

        Raises:
            ConfigError: 出现未知开关短名，或同一开关同时被开启与关闭。
        """
        conflict = set(enable) & set(disable)
        if conflict:
            raise ConfigError(f"开关同时被开启与关闭: {sorted(conflict)}")

        updates: dict[str, bool] = {}
        for alias in enable:
            updates[self._resolve_alias(alias)] = True
        for alias in disable:
            updates[self._resolve_alias(alias)] = False
        return replace(self, **updates)

    def as_dict(self) -> dict[str, bool]:
        """导出为字典，用于写进评测报告的开关快照。"""
        return {
            field: getattr(self, field) for field in sorted(SWITCH_ALIASES.values())
        }

    @staticmethod
    def _resolve_alias(alias: str) -> str:
        """把短名解析成完整字段名。

        同时接受短名与完整字段名，避免使用者记不清该写哪个。

        Raises:
            ConfigError: 未知开关名。
        """
        if alias in SWITCH_ALIASES:
            return SWITCH_ALIASES[alias]
        if alias in SWITCH_ALIASES.values():
            return alias
        valid = ", ".join(sorted(SWITCH_ALIASES))
        raise ConfigError(f"未知的消融开关: {alias}。可用短名: {valid}")


def config_fingerprint(ablation: AblationConfig, agentic: AgenticConfig) -> str:
    """一次运行的完整配置指纹：消融开关 + Agentic 参数。

    为什么必须合并成一个函数而不是各算各的：开关与参数都会改变结果。
    若只对开关取指纹，`max_retry=1` 与 `max_retry=2` 会得到同一个指纹，
    两份报告看起来「配置相同」，实际成本与延迟差一倍 —— 那样的报告
    无法用于归因，而本项目做消融的全部价值就在归因。

    Args:
        ablation: 本次运行的开关快照。
        agentic: 本次运行的自修正参数。

    Returns:
        SHA-256 前 8 位，写入报告与日志。
    """
    payload = json.dumps(
        {"ablation": ablation.as_dict(), "agentic": agentic.as_dict()},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:8]
