"""摄取中间产物导出。

职责：把流水线各阶段的领域对象序列化为 JSON，写到指定目录，供调试与学习
时逐阶段核对输入输出。

在分层中的位置：编排层 pipeline 的辅助模块。只被 `IndexingPipeline` 使用，
不参与能力层算法，也不影响写入 Milvus 的数据。

设计要点：
- **为什么递归转换而不是直接 `json.dumps(asdict(...))`**：领域对象里混有
  `datetime`、`Enum`、`Path`、`tuple`，`json` 默认无法处理。递归转换把这些
  类型统一成字符串或列表，避免每个调用点各写一份 `default`。
- **为什么导出失败只告警不抛错**：中间产物是调试旁路，磁盘满或目录无权限
  不应让整批索引失败。真正的写入失败由存储层抛 `StorageError`，两者边界分开。
"""

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any


def to_jsonable(value: Any) -> Any:
    """把领域对象转换成可被 `json.dumps` 处理的结构。

    Args:
        value: 任意领域对象、容器或标量。

    Returns:
        只含 dict / list / str / int / float / bool / None 的结构。
    """
    if is_dataclass(value) and not isinstance(value, type):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    return value


def dump_json(path: Path, payload: Any) -> Path:
    """把 payload 写成格式化 JSON。

    Args:
        path: 目标文件路径，父目录不存在时自动创建。
        payload: 待导出的对象。

    Returns:
        实际写入的路径。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path
