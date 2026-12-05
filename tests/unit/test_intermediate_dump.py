"""中间产物导出测试。"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

from shopkeeper_brain.pipeline.intermediate_dump import dump_json, to_jsonable


class _Status(Enum):
    ACTIVE = "active"


@dataclass(frozen=True)
class _Nested:
    path: Path
    created_at: datetime


@dataclass(frozen=True)
class _Payload:
    doc_id: str
    status: _Status
    nested: _Nested
    models: tuple[str, ...]


def test_to_jsonable_converts_domain_types() -> None:
    """datetime / Enum / Path / tuple 都应转成 JSON 原生类型。"""
    payload = _Payload(
        doc_id="doc-1",
        status=_Status.ACTIVE,
        nested=_Nested(
            path=Path("data/raw/a.pdf"),
            created_at=datetime(2026, 12, 5, 1, 2, 3, tzinfo=UTC),
        ),
        models=("G540", "S540"),
    )

    converted = to_jsonable(payload)

    assert converted["status"] == "active"
    assert converted["nested"]["path"] == "data/raw/a.pdf"
    assert converted["nested"]["created_at"] == "2026-12-05T01:02:03+00:00"
    assert converted["models"] == ["G540", "S540"]


def test_dump_json_writes_utf8_json(tmp_path: Path) -> None:
    """写入文件应保留中文且自动创建父目录。"""
    target = tmp_path / "nested" / "stage.json"

    dump_json(target, {"标题": "内存安装", "count": 2})

    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved == {"标题": "内存安装", "count": 2}
