"""0439/0442：V12 reduced-quintic 候选、四关与闭环契约。"""
from __future__ import annotations

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    detect,
    replay_modification,
    self_modify_once,
    validate,
    variable_projection,
)
from causal_rsi.modify.patch import materialize_candidate
from causal_rsi.modify.propose import (
    _propose_reduced_quintic,
    bind_quadratic_propose,
)
from causal_rsi.modify.rule import (
    _quadratic_target_enabled,
    _quintic_target_enabled,
)
from causal_rsi.reason import predict
from causal_rsi.recursive import install_quadratic_propose_interface


V12_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 12,
    "quadratic_target_enabled": True,
    "quintic_target_enabled": True,
}
V12_ORDER = "quadratic_fit,counterexample_offset,affine_fit"
SPECIAL = ValidationConfig(40, 30, 20)


def _base_graph(var="x"):
    return CausalIR([
        Node(var, "variable", (), Lit(0), {}),
        Node("y", "variable", (var,), Op("add", (Var(var), Lit(2))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def _graph(meta=None, order=V12_ORDER):
    nodes = list(_base_graph().nodes)
    nodes.extend((
        Node("propose", "rule", (), Lit(order), dict(V12_META if meta is None else meta)),
        Node(
            "validate", "rule", (), Lit("read-only-interface"),
            {"interface": "validate", "read_only": True, "version": 1},
        ),
    ))
    return CausalIR(nodes)


def _evidence():
    return (
        Evidence("h1", "history", {"x": 0}, {"y": 2, "z": 4}),
        Evidence("c1", "counterexample", {"x": -2}, {"y": -30, "z": -60}),
    )


def _probes():
    return {"p1": {"x": 3}}


def _fifth_power(var="x"):
    power = Var(var)
    for _ in range(4):
        power = Op("mul", (power, Var(var)))
    return power


def _truth(a=1, b=2):
    return Op("add", (Op("mul", (Lit(a), _fifth_power())), Lit(b)))


def _gap_parts(graph, evidence):
    gap = detect(graph, evidence)[0]
    target = graph.node(gap.target)
    history = next(item for item in evidence if item.role == "history")
    counter = next(item for item in evidence if item.eid == gap.evidence_id)
    return gap, target, history, counter


@pytest.fixture()
def quintic_binding():
    yield
    bind_quadratic_propose(False)


def test_v12_exact_meta_enables_quintic_and_quadratic_flags():
    graph = _graph()
    assert graph.node("propose").meta == V12_META
    assert _quintic_target_enabled(graph) is True
    assert _quadratic_target_enabled(graph) is True


def test_v11_flag_is_unchanged_and_does_not_enable_quintic():
    graph = install_quadratic_propose_interface(_base_graph())
    assert _quadratic_target_enabled(graph) is True
    assert _quintic_target_enabled(graph) is False


@pytest.mark.parametrize(
    ("field", "value"),
    [("unexpected", True), ("version", 12.0), ("quintic_target_enabled", 1)],
)
def test_nonexact_v12_meta_is_rejected(field, value):
    meta = dict(V12_META)
    meta[field] = value
    with pytest.raises(ValueError):
        _quintic_target_enabled(_graph(meta=meta))


def test_quintic_two_point_fit_and_candidate_priority():
    graph = _graph()
    evidence = _evidence()
    candidates = _propose_reduced_quintic(*_gap_parts(graph, evidence))
    assert [item.candidate_id for item in candidates] == [
        "quintic_fit", "counterexample_offset", "affine_fit",
    ]
    assert candidates[0].body == _truth()
    assert candidates[1].body == Op("add", (Var("x"), Lit(-28)))
    assert candidates[2].body == Op(
        "add", (Op("mul", (Var("x"), Lit(16))), Lit(2)),
    )


def test_quintic_fractional_coefficient_is_preserved():
    graph = _graph()
    evidence = (
        Evidence("h1", "history", {"x": 0}, {"y": 2, "z": 4}),
        Evidence("c1", "counterexample", {"x": 1}, {"y": 2.5, "z": 5}),
    )
    candidate = _propose_reduced_quintic(*_gap_parts(graph, evidence))[0]
    assert candidate.body == _truth(a=0.5, b=2)
    projected = variable_projection(materialize_candidate(graph, candidate))
    assert predict(projected, {"x": 2}).values["y"] == 18


def test_quintic_singular_same_input_rejected():
    graph = _graph()
    evidence = (
        Evidence("h1", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c1", "counterexample", {"x": 1}, {"y": 4, "z": 8}),
    )
    with pytest.raises(ValueError, match="五次方不得相同"):
        _propose_reduced_quintic(*_gap_parts(graph, evidence))


def test_quintic_missing_expected_field_rejected():
    graph = _graph()
    evidence = (
        Evidence("h1", "history", {"x": 0}, {"y": 2, "z": 4}),
        Evidence("c1", "counterexample", {"x": -2}, {"z": -60}),
    )
    gap, target, history, counter = _gap_parts(graph, evidence)
    with pytest.raises(ValueError, match="缺少五次拟合"):
        _propose_reduced_quintic(gap, target, history, counter)


def test_quintic_multi_input_target_rejected():
    graph = _graph()
    evidence = _evidence()
    gap, _, history, counter = _gap_parts(graph, evidence)
    target = Node("y", "variable", ("x", "w"), Op("add", (Var("x"), Lit(2))), {})
    with pytest.raises(ValueError, match="单输入"):
        _propose_reduced_quintic(gap, target, history, counter)


def test_quintic_default_budget_rejected_but_high_budget_passes_four_gates():
    graph = _graph()
    evidence = _evidence()
    candidate = _propose_reduced_quintic(*_gap_parts(graph, evidence))[0]
    default_report = validate(graph, candidate, evidence, _probes(), ValidationConfig())
    assert default_report.passed is False
    assert default_report.gates[3].reason == "resource_budget_exceeded"
    report = validate(graph, candidate, evidence, _probes(), SPECIAL)
    assert report.passed is True
    assert [gate.reason for gate in report.gates] == ["ok", "ok", "ok", "ok"]


def test_default_binding_has_no_quintic_candidate(quintic_binding):
    bind_quadratic_propose(False)
    trace = self_modify_once(
        _graph(), _evidence(), _probes(), enabled=True,
        validation_config=SPECIAL,
    )
    assert "quintic_fit" not in [item.candidate_id for item in trace.candidates]


def test_bound_loop_applies_quintic_truth_and_replay_has_zero_drift(quintic_binding):
    bind_quadratic_propose(True)
    graph = _graph()
    evidence = _evidence()
    probes = _probes()
    trace = self_modify_once(
        graph, evidence, probes, enabled=True,
        validation_config=SPECIAL,
    )
    assert trace.status == "applied"
    assert [item.candidate_id for item in trace.candidates] == [
        "quintic_fit", "counterexample_offset", "affine_fit",
    ]
    assert [report.passed for report in trace.validations] == [True, False, True]
    assert trace.final_graph.node("y").body == _truth()
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash,
    )
    replayed = replay_modification(
        restored, graph, evidence, probes, enabled=True,
        validation_config=SPECIAL,
        expected_head_hash=trace.event_log.head_hash,
    )
    assert replayed.to_json() == trace.to_json()


def test_default_budget_loop_falls_back_to_affine_not_quintic(quintic_binding):
    bind_quadratic_propose(True)
    trace = self_modify_once(
        _graph(), _evidence(), _probes(), enabled=True,
        validation_config=ValidationConfig(),
    )
    assert trace.status == "applied"
    assert [report.passed for report in trace.validations] == [False, False, True]
    assert trace.final_graph.node("y").body == Op(
        "add", (Op("mul", (Var("x"), Lit(16))), Lit(2)),
    )
