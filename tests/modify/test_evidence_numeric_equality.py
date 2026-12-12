"""0363：证据覆盖的精确数值相等与安全边界契约。"""

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    Evidence,
    ModificationTrace,
    replay_modification,
    self_modify_once,
    validate,
)
from causal_rsi.modify.validate import _explanatory_power


def _node(nid: str, body: object) -> Node:
    return Node(nid, "variable", (), body, {})


def _coverage(before: object, after: object, expected: object):
    graph = CausalIR([_node("x", Lit(0)), _node("y", before)])
    candidate = CausalIR([_node("x", Lit(0)), _node("y", after)])
    evidence = (Evidence("c1", "counterexample", {"x": 0}, {"y": expected}),)
    return _explanatory_power(graph, candidate, evidence)


def _gate(report, name: str):
    return next(item for item in report.gates if item.name == name)


def test_f3_quadratic_float_predictions_cover_integer_evidence() -> None:
    graph = CausalIR([
        _node("x", Lit(0)),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(2))), {}),
        Node("z", "variable", ("y",), Op("add", (Var("y"), Lit(5))), {}),
    ])
    quadratic = Op("add", (
        Op("mul", (Op("mul", (Var("x"), Lit(1.5))), Var("x"))),
        Lit(2),
    ))
    candidate = CandidatePatch("quadratic_fit", "y", quadratic)
    evidence = (
        Evidence("h1", "history", {"x": 0}, {"y": 2, "z": 7}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 8, "z": 13}),
    )

    report = validate(graph, candidate, evidence, {"p": {"x": 3}})

    assert _gate(report, "explanatory_power").passed


def test_evidence_numbers_compare_by_exact_value_across_int_and_float() -> None:
    assert _coverage(Lit(0), Lit(8.0), 8).passed
    assert _coverage(Lit(0), Lit(8), 8.0).passed


def test_evidence_bool_is_never_equal_to_number() -> None:
    assert not _coverage(Lit(0), Lit(1), True).passed
    assert not _coverage(Lit(1), Lit(True), 1).passed
    assert not _coverage(Lit(0), Lit(0.0), False).passed


def test_evidence_zero_accepts_positive_float_but_preserves_negative_sign() -> None:
    assert _coverage(Lit(1), Lit(0.0), 0).passed
    assert _coverage(Lit(1), Lit(0), 0.0).passed
    assert not _coverage(Lit(1), Lit(-0.0), 0).passed
    assert not _coverage(Lit(1), Lit(0), -0.0).passed


def test_evidence_large_integer_is_not_rounded_to_float() -> None:
    assert not _coverage(
        Lit(0), Lit(9007199254740992.0), 9007199254740993
    ).passed


def test_evidence_non_numeric_scalars_keep_strict_equality() -> None:
    assert _coverage(Lit("before"), Lit("same"), "same").passed
    assert not _coverage(Lit("before"), Lit("different"), "same").passed
    assert not _coverage(Lit(None), Lit(0), None).passed


def test_replay_rejects_bool_int_drift_and_lit_types_remain_strict() -> None:
    graph = CausalIR([
        _node("x", Lit(0)),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(1))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])
    evidence = (Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),)
    probes = {"p": {"x": True}}
    trace = ModificationTrace.from_json(
        self_modify_once(graph, evidence, probes, enabled=True).to_json()
    )
    assert trace.status == "no_gap"
    assert replay_modification(trace, graph, evidence, probes).to_json() == trace.to_json()

    with pytest.raises(ValueError, match="重放漂移"):
        replay_modification(trace, graph, evidence, {"p": {"x": 1}})
    assert Lit(1) != Lit(1.0)
