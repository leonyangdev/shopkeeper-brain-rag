"""条件路由：图里唯一的分支点。

职责：根据质量评估结果决定下一步走生成、重试还是拒答。

在分层中的位置：编排层 `orchestration/`。

设计要点：
- **为什么路由是纯函数**：路由只能读状态，不能调能力、不能发 IO。
  这样每个分支都能用一行状态字典单测，而不必构造完整图与真实检索组件。
  「重试最多 2 次且不会死循环」是这个项目最容易被写错的地方，
  必须能独立验证。
- **为什么重试上限来自状态里的 `max_retry`**：若从这里读 `settings`，
  路由就依赖配置单例，单测必须改环境变量；放进状态的另一个好处是它会被
  Checkpointer 冻结 —— 一次运行中途改配置不会让上限漂移。
"""

from shopkeeper_brain.orchestration.state import AgentState

# 路由返回的节点名，与 `builder.py` 里注册的节点名一一对应。
NODE_GENERATE = "generate"
NODE_REWRITE = "rewrite"
NODE_REFUSE = "refuse"


def route_after_evaluation(state: AgentState) -> str:
    """质量评估后的去向。

    判定顺序固定为「达标 → 生成 → 还有预算重试 → 否则拒答」，且最后一步是
    兜底分支，因此永远有终点，不会出现「三个条件都不满足」而卡住的情况。

    Args:
        state: 当前状态，读取 `quality_passed` / `attempts` / `max_retry`。

    Returns:
        `generate`、`rewrite` 或 `refuse`。
    """
    if state.get("quality_passed"):
        return NODE_GENERATE

    attempts = int(state.get("attempts", 0))
    max_retry = int(state.get("max_retry", 0))
    # attempts 是「已执行的检索轮次」，重试次数 = attempts - 1。
    # 例：max_retry=2 时允许 3 轮检索，第 3 轮失败后必拒答。
    if attempts - 1 < max_retry:
        return NODE_REWRITE
    return NODE_REFUSE
