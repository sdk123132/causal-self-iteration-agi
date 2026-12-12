"""docs/0093 的多 gap 证据条件目标选择契约。Q7+Q1/L2。"""

import inspect

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import Evidence
from causal_rsi.modify.selection import rank_gaps, select_gap


def variable(nid, body, inputs=()):
    return Node(nid, "variable", inputs, body, {})


def scene(which):
    if which == "S1":
        graph = CausalIR([
            variable("x", Lit(0)),
            variable("a", Op("add", (Var("x"), Lit(1))), ("x",)),
            variable("b", Op("mul", (Lit(2), Var("a"))), ("a",)),
            variable("c", Op("add", (Var("b"), Lit(3))), ("b",)),
        ])
        up_initial = Evidence("e_up", "counterexample", {"x": 2}, {"a": 4})
        up_flipped = Evidence(
            "e_up", "counterexample", {"x": 2}, {"a": 4, "b": 7, "c": 10}
        )
        down = Evidence(
            "e_down", "counterexample", {"x": 2}, {"b": 7, "c": 10}
        )
        covered = Evidence(
            "e_none", "counterexample", {"x": 2}, {"a": 3, "b": 6, "c": 9}
        )
        return graph, up_initial, up_flipped, down, covered, "b", "a"
    if which == "S2":
        graph = CausalIR([
            variable("x", Lit(0)),
            variable("u", Op("add", (Var("x"), Lit(2))), ("x",)),
            variable("v", Op("mul", (Lit(3), Var("u"))), ("u",)),
            variable("w", Op("add", (Var("v"), Lit(1))), ("v",)),
        ])
        up_initial = Evidence("e_up", "counterexample", {"x": 2}, {"u": 5})
        up_flipped = Evidence(
            "e_up", "counterexample", {"x": 2}, {"u": 5, "v": 13, "w": 14}
        )
        down = Evidence(
            "e_down", "counterexample", {"x": 2}, {"v": 13, "w": 14}
        )
        covered = Evidence(
            "e_none", "counterexample", {"x": 2}, {"u": 4, "v": 12, "w": 13}
        )
        return graph, up_initial, up_flipped, down, covered, "v", "u"
    raise ValueError(which)


def test_scope_priority_and_evidence_flip_select_different_real_targets():
    for which in ("S1", "S2"):
        graph, up_initial, up_flipped, down, _, initial_target, flipped_target = scene(which)
        initial = rank_gaps(graph, (up_initial, down))
        flipped = rank_gaps(graph, (up_flipped, down))
        assert [(gap.evidence_id, gap.target, len(gap.actual)) for gap in initial] == [
            ("e_down", initial_target, 2), ("e_up", "a" if which == "S1" else "u", 1)
        ]
        assert [(gap.evidence_id, gap.target, len(gap.actual)) for gap in flipped] == [
            ("e_up", flipped_target, 3), ("e_down", initial_target, 2)
        ]
        assert select_gap(graph, (up_initial, down)).target == initial_target
        assert select_gap(graph, (up_flipped, down)).target == flipped_target


def test_topological_and_evidence_id_tie_breaks_are_order_independent():
    graph, up_initial, _, down, _, _, _ = scene("S1")
    same_a = Evidence("e_a", "counterexample", {"x": 2}, {"a": 4})
    same_z = Evidence("e_z", "counterexample", {"x": 2}, {"a": 4})
    assert [gap.evidence_id for gap in rank_gaps(graph, (same_z, same_a))] == [
        "e_a", "e_z"
    ]
    assert [gap.evidence_id for gap in rank_gaps(graph, (same_a, same_z))] == [
        "e_a", "e_z"
    ]
    assert [gap.evidence_id for gap in rank_gaps(graph, (up_initial, down))] == [
        "e_down", "e_up"
    ]


def test_external_prompt_cannot_change_selection_and_is_strictly_boolean():
    for which in ("S1", "S2"):
        graph, up_initial, up_flipped, down, _, _, _ = scene(which)
        for up in (up_initial, up_flipped):
            before = graph.to_json()
            without_prompt = select_gap(graph, (up, down), external_prompt=False)
            with_prompt = select_gap(graph, (up, down), external_prompt=True)
            assert with_prompt.to_json() == without_prompt.to_json()
            assert graph.to_json() == before
            with pytest.raises(TypeError, match="external_prompt"):
                select_gap(graph, (up, down), external_prompt=1)


def test_no_gap_single_gap_reverse_input_and_input_immutability():
    for which in ("S1", "S2"):
        graph, up_initial, up_flipped, down, covered, initial_target, flipped_target = scene(which)
        before = graph.to_json()
        assert rank_gaps(graph, (covered,)) == ()
        assert select_gap(graph, (covered,)) is None
        single = select_gap(graph, (down,))
        assert single.evidence_id == "e_down" and single.target == initial_target
        for up, target in ((up_initial, initial_target), (up_flipped, flipped_target)):
            forward = rank_gaps(graph, (up, down))
            reverse = rank_gaps(graph, (down, up))
            assert [gap.to_json() for gap in reverse] == [gap.to_json() for gap in forward]
            assert select_gap(graph, (down, up)).target == target
        assert graph.to_json() == before


def test_public_exports_and_legacy_modification_surface_remain_unchanged():
    import causal_rsi.modify as modify
    from causal_rsi.modify.initiation import run_initiation
    from causal_rsi.modify.loop import self_modify_once
    from causal_rsi.modify.propose import propose

    assert modify.rank_gaps is rank_gaps and modify.select_gap is select_gap
    assert list(inspect.signature(propose).parameters) == ["graph", "gaps", "evidence"]
    assert "external_prompt" not in inspect.signature(self_modify_once).parameters
    assert "selection" not in inspect.signature(run_initiation).parameters
