"""Agentic RAG 的运行参数。

职责：把自修正闭环里「不是开关、但会改变行为与成本」的数值集中成一个
不可变值对象，供 API 请求、评测脚本与流水线共用。

在分层中的位置：领域层 core/，与 `AblationConfig` 平级，被编排层与组合根持有。

设计要点：
- **为什么不把这些数值塞进 `AblationConfig`**：那个对象的语义是「一个字段
  控制一项技术」，全部是布尔开关，`as_dict()` 也按布尔字典被前端与报告消费。
  重试次数、阈值这些是「同一技术的强度」，混进去会让开关快照的类型变脏。
- **为什么必须能算指纹**：`max_retry` 从 2 改成 1，Recall 可能一分不差，
  但 LLM 调用次数与 P95 延迟会明显变化。若指纹不覆盖这些参数，两次消融
  报告会被误认为「同一配置」，归因直接失效。
- **为什么放在 core 而不是 config**：它是编排层与评测脚本共享的领域值对象，
  而 `Settings` 属于配置层、依赖 pydantic。这里的校验用 `ConfigError`，
  与 `AblationConfig` 的行为保持一致，能力层不需要感知配置框架。
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace

from shopkeeper_brain.exceptions import ConfigError

# 与上下文质量评估的 [0, 1] 分数区间一致。单独列出来，校验时不用重复手写。
_UNIT_INTERVAL_FIELDS = (
    "context_quality_threshold",
    "context_quality_min_strength",
    "context_quality_min_coverage",
    "grounding_min_overlap",
)


@dataclass(frozen=True)
class AgenticConfig:
    """自修正闭环的运行参数。

    每个字段都有默认值，且与服务端配置的默认值一致 —— 这样在不传
    `agentic` 的请求里，行为与阶段 5 的直线路径完全相同。

    Args:
        max_retry: 最大重试次数。0 表示首轮不合格就直接拒答。
        context_quality_threshold: 上下文质量综合分阈值。
        context_quality_min_strength: 精排首条分数下限。综合分够但首条
            证据过弱，仍视为不达标。
        context_quality_min_coverage: 查询词项覆盖率下限。
        grounding_min_overlap: 答案与上下文的最低重合度。低于它只记告警：
            答案已经流式输出，退回去重答会让用户看到两段矛盾的文本。
        history_turns: 多轮记忆保留的轮数（一轮 = 一问一答）。
            只在启用会话记忆时生效。
    """

    max_retry: int = 2
    context_quality_threshold: float = 0.6
    context_quality_min_strength: float = 0.35
    context_quality_min_coverage: float = 0.3
    grounding_min_overlap: float = 0.3
    history_turns: int = 3

    def __post_init__(self) -> None:
        """校验范围。

        为什么在值对象里校验而不是只靠 API 的 Pydantic 模型：评测脚本与
        单元测试直接构造这个对象，绕过 HTTP 层。阈值 1.5 不会报错，只会让
        「每道题都不达标」看起来像检索退化 —— 这种静默错误必须尽早失败。

        Raises:
            ConfigError: 重试轮数、历史轮数为负，或比例参数超出 [0, 1]。
        """
        if self.max_retry < 0:
            raise ConfigError(f"max_retry 不能为负，当前 {self.max_retry}")
        if self.history_turns < 0:
            raise ConfigError(f"history_turns 不能为负，当前 {self.history_turns}")
        for name in _UNIT_INTERVAL_FIELDS:
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ConfigError(f"{name} 必须位于 [0, 1]，当前 {value}")

    def with_overrides(self, overrides: Mapping[str, object]) -> "AgenticConfig":
        """返回应用了覆盖值的新配置。

        不原地修改：与 `AblationConfig` 一样，一次实验的参数不能污染下一次。

        Args:
            overrides: 字段名 → 新值。值允许是命令行传来的字符串
                （如 `{"max_retry": "1"}`），按字段本身的类型自动转换。

        Returns:
            覆盖后的新实例。

        Raises:
            ConfigError: 出现未知字段名，或值无法转换成该字段的类型。
        """
        valid = {field.name for field in fields(self)}
        unknown = set(overrides) - valid
        if unknown:
            raise ConfigError(
                f"未知的 Agentic 参数: {sorted(unknown)}；可用参数: {sorted(valid)}"
            )

        updates: dict[str, int | float] = {}
        for name, raw in overrides.items():
            current = getattr(self, name)
            try:
                # int 与 float 分开转换：全部转 float 会让报告里出现
                # "2.0 次重试" 这种读起来别扭的数字，也会破坏严格相等比较。
                updates[name] = int(raw) if isinstance(current, int) else float(raw)
            except (TypeError, ValueError) as error:
                raise ConfigError(
                    f"Agentic 参数 {name} 需要数值，收到 {raw!r}"
                ) from error
        return replace(self, **updates)

    def as_dict(self) -> dict[str, int | float]:
        """导出为字典，用于配置快照与指纹。

        指纹不在这里算：一次运行的指纹必须同时覆盖开关，交给
        `core.ablation.config_fingerprint` 合并计算，避免调用方只拿到
        参数指纹就当成完整配置。
        """
        return {field.name: getattr(self, field.name) for field in fields(self)}
