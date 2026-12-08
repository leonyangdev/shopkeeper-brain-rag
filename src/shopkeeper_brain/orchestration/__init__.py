"""Agentic RAG 编排层（阶段 6）。

职责：用 LangGraph 把「改写 → 召回 → 融合精排 → 质量评估 →（不合格则重试）
→ 生成 → 落地校验」串成带环的工作流，并保留完整的节点级轨迹。

在分层中的位置：与 `pipeline/` 同属编排层。依赖方向恒定
`pipeline/ → orchestration/ → core/ · 能力层抽象`，`orchestration/` 不 import
`pipeline/` 与任何能力层具体实现 —— 具体能力由 `pipeline/rag.py` 以
`AgentServices` 的形式注入，因此图本身可以在单测里用假组件跑通。

设计要点：
- **图状态只放原始类型**：LangGraph 的 Checkpointer 会把状态序列化后持久化。
  若把 `RetrievedChunk`、`Answer` 这类领域对象塞进状态，
  `InMemorySaver` 会告警「反序列化未注册类型」，换成持久化后端时直接失败。
  因此重对象放在运行期上下文（`AgentRunContext`），状态里只留字符串、数值与
  轻量字典。
- **环只有一处**：`evaluate_context` 不达标时回到 `rewrite`，且重试次数由
  状态里的 `max_retry` 控制。其余流程仍是直线 —— 图的价值在于这个环，
  不在于把每一步画成方框。
"""
