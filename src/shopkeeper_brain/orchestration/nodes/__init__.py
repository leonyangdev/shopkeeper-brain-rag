"""图节点包。

每个节点单独一个模块，好处是「节点要改时只改一个文件」，也便于单测直接
实例化某个节点。节点之间不互相 import —— 需要共享的契约在
`orchestration/contracts.py`，共享的状态在 `orchestration/state.py`。
"""
