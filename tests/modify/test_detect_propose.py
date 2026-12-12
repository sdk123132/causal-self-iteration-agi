"""docs/0005 的变量投影、detect/propose 契约。纲领坐标：Q1/L1。"""

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    DetectionGap,
    Evidence,
    detect,
    propose,
    variable_projection,
)
from causal_rsi.reason import predict
from causal_rsi.recursive import install_readonly_recursive_interface


def variable(nid, body, inputs=()):
    return Node(nid, "variable", inputs, body, {})


def full_graph():
    return install_readonly_recursive_interface(CausalIR([
        variable("z", Op("mul", (Var("y"), Lit(2))), ("y",)),
        variable("x", Lit(0)),
        variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
    ]))


def evidence():
    return (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def test_variable_projection_preserves_complete_ir_and_readonly_rules():
    graph = full_graph()
    before = graph.to_json()

    projected = variable_projection(graph)

    assert graph.to_json() == before
    assert [node.nid for node in projected.nodes] == ["x", "y", "z"]
    assert predict(projected, {"x": 2}).values == {"x": 2, "y": 3, "z": 6}
    assert graph.node("propose").kind == "rule"
    assert graph.node("validate").meta["read_only"] is True


def test_detect_finds_earliest_direct_mismatch_not_downstream_root_cause():
    gaps = detect(full_graph(), evidence())

    assert len(gaps) == 1
    gap = gaps[0]
    assert gap.evidence_id == "c1"
    assert gap.target == "y"
    assert gap.actual == {"y": 3, "z": 6}
    assert gap.expected == {"y": 5, "z": 10}
    assert DetectionGap.from_json(gap.to_json()) == gap


def test_detect_rejects_uncovered_history_and_duplicate_evidence_ids():
    graph = full_graph()
    bad_history = (
        Evidence("h1", "history", {"x": 0}, {"y": 99}),
        evidence()[1],
    )
    with pytest.raises(ValueError, match="历史证据.*未覆盖"):
        detect(graph, bad_history)

    with pytest.raises(ValueError, match="重复.*eid"):
        detect(graph, (evidence()[0], evidence()[0]))


def test_propose_exact_preregistered_order_ast_and_json_roundtrip():
    gaps = detect(full_graph(), evidence())

    candidates = propose(full_graph(), gaps, evidence())

    assert [item.candidate_id for item in candidates] == [
        "counterexample_offset",
        "affine_fit",
    ]
    assert candidates[0].body == Op("add", (Var("x"), Lit(3)))
    assert candidates[1].body == Op(
        "add", (Op("mul", (Var("x"), Lit(2))), Lit(1))
    )
    assert all(item.target == "y" for item in candidates)
    assert CandidatePatch.from_json(candidates[1].to_json()) == candidates[1]


def test_propose_is_deterministic_and_refuses_rule_target():
    graph = full_graph()
    gaps = detect(graph, evidence())
    assert [item.to_json() for item in propose(graph, gaps, evidence())] == [
        item.to_json() for item in propose(graph, gaps, tuple(reversed(evidence())))
    ]
    forged = DetectionGap(
        "c1", "propose", {"propose": "old"}, {"propose": "new"}
    )
    with pytest.raises(ValueError, match="仅支持 variable"):
        propose(graph, (forged,), evidence())


def test_evidence_strict_roundtrip_rejects_bool_int_confusion():
    item = evidence()[0]
    assert Evidence.from_json(item.to_json()) == item
    forged = item.to_dict()
    forged["expected"]["y"] = True
    restored = Evidence.from_dict(forged)
    assert restored != item
