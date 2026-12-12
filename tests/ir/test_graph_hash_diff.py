"""M0-2 CausalIR 内容哈希与结构化 diff 契约。纲领坐标：Q1/L0。"""

import re

import pytest

from causal_rsi.ir import CausalIR, Lit, Node


def node(nid: str, value: object = 0, **meta: object) -> Node:
    return Node(nid, "variable", (), Lit(value), meta)


def test_hash_and_empty_diff_ignore_input_node_order() -> None:
    nodes = [node("c"), node("a"), node("b")]
    left = CausalIR(nodes)
    right = CausalIR(reversed(nodes))

    assert left.content_hash() == right.content_hash()
    assert re.fullmatch(r"[0-9a-f]{64}", left.content_hash())
    assert left.diff(right) == {"added": [], "removed": [], "changed": []}


def test_hash_ignores_meta_key_insertion_order() -> None:
    left = CausalIR([Node("a", "variable", (), Lit(0), {"x": 1, "y": 2})])
    right = CausalIR([Node("a", "variable", (), Lit(0), {"y": 2, "x": 1})])
    assert left.content_hash() == right.content_hash()
    assert left.diff(right)["changed"] == []


def test_body_change_is_located_with_before_and_after() -> None:
    before = CausalIR([node("a", 0)])
    after = CausalIR([node("a", 1)])

    assert before.content_hash() != after.content_hash()
    delta = before.diff(after)
    assert delta["added"] == []
    assert delta["removed"] == []
    assert len(delta["changed"]) == 1
    change = delta["changed"][0]
    assert change["nid"] == "a"
    assert change["before"]["body"] == {"type": "lit", "value": 0}
    assert change["after"]["body"] == {"type": "lit", "value": 1}


def test_meta_change_affects_hash_and_diff() -> None:
    before = CausalIR([node("a", confidence=0.5)])
    after = CausalIR([node("a", confidence=0.75)])
    change = before.diff(after)["changed"][0]
    assert before.content_hash() != after.content_hash()
    assert change["before"]["meta"] == {"confidence": 0.5}
    assert change["after"]["meta"] == {"confidence": 0.75}


def test_added_and_removed_nodes_follow_diff_direction() -> None:
    before = CausalIR([node("removed"), node("shared")])
    after = CausalIR([node("added"), node("shared")])

    delta = before.diff(after)
    assert [item["nid"] for item in delta["added"]] == ["added"]
    assert [item["nid"] for item in delta["removed"]] == ["removed"]
    assert delta["changed"] == []


def test_diff_entries_are_sorted_by_node_id() -> None:
    before = CausalIR([node("z-removed"), node("b", 0), node("a", 0)])
    after = CausalIR([node("z-added"), node("b", 1), node("a", 1), node("c-added")])

    delta = before.diff(after)
    assert [item["nid"] for item in delta["added"]] == ["c-added", "z-added"]
    assert [item["nid"] for item in delta["removed"]] == ["z-removed"]
    assert [item["nid"] for item in delta["changed"]] == ["a", "b"]


@pytest.mark.parametrize(("left", "right"), [(1, True), (0.0, -0.0)])
def test_type_and_signed_zero_changes_cannot_hide(left, right) -> None:
    before = CausalIR([node("a", left)])
    after = CausalIR([node("a", right)])
    assert before != after
    assert before.content_hash() != after.content_hash()
    assert [item["nid"] for item in before.diff(after)["changed"]] == ["a"]


def test_diff_rejects_non_graph_and_result_is_fresh() -> None:
    graph = CausalIR([node("a")])
    with pytest.raises(TypeError, match="仅接受另一个 CausalIR"):
        graph.diff({"nodes": []})

    delta = graph.diff(CausalIR([]))
    delta["removed"][0]["nid"] = "changed"
    assert graph.node("a").nid == "a"
