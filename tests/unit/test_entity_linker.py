"""实体链接器的单元测试。

覆盖重点：型号/故障码候选、名称最长匹配、故障码作用域过滤。
链接错误不会抛异常，只会让图谱召回静默变差，因此必须用单测锁住。
"""

from __future__ import annotations

from shopkeeper_brain.knowledge_graph.entity_linker import EntityLinker


class _FakeGraphStore:
    """只提供实体名称表的图存储替身。"""

    def __init__(self, names: list[tuple[str, str]]) -> None:
        self._names = names

    def list_entity_names(self, limit: int = 5000) -> list[tuple[str, str]]:
        return self._names[:limit]


def test_model_and_fault_candidates_are_generated() -> None:
    """问题里的型号与故障码都要变成候选 ID，交给图本身消歧。"""
    linker = EntityLinker(_FakeGraphStore([]))  # type: ignore[arg-type]

    ids = linker.link("G540 报 E4 怎么处理")

    assert "Product:g540" in ids
    assert "Fault:g540:e4" in ids
    # 型号本身不再被当成故障码，避免生成 Fault:g540:g540 这类噪声节点。
    assert "Fault:g540:g540" not in ids


def test_graph_names_are_matched() -> None:
    """中文实体只能靠图谱名称表链接。"""
    linker = EntityLinker(
        _FakeGraphStore([("Component:内存条", "内存条")])  # type: ignore[arg-type]
    )

    assert "Component:内存条" in linker.link("内存条怎么安装")


def test_longest_name_wins() -> None:
    """同时存在「内存」与「内存条」时只链接更具体的那个。"""
    linker = EntityLinker(
        _FakeGraphStore(
            [
                ("Component:内存", "内存"),
                ("Component:内存条", "内存条"),
            ]
        )  # type: ignore[arg-type]
    )

    ids = linker.link("内存条怎么安装")

    assert "Component:内存条" in ids
    assert "Component:内存" not in ids


def test_fault_scope_is_filtered_by_query_model() -> None:
    """问题明确型号时，不能把其它型号的同名故障码也链接进来。"""
    linker = EntityLinker(
        _FakeGraphStore(
            [
                ("Fault:g540:e4", "E4"),
                ("Fault:s520:e4", "E4"),
            ]
        )  # type: ignore[arg-type]
    )

    ids = linker.link("G540 报 E4")

    assert "Fault:g540:e4" in ids
    assert "Fault:s520:e4" not in ids


def test_blank_query_returns_empty() -> None:
    """空白问题不做链接，避免把空字符串当成匹配一切。"""
    linker = EntityLinker(_FakeGraphStore([("Component:内存条", "内存条")]))  # type: ignore[arg-type]

    assert linker.link("   ") == []
