"""M5-189：外层轨迹预算恢复、rollback 与深拷贝契约。"""
from __future__ import annotations

import importlib

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import Evidence
from causal_rsi.modify.validate import ValidationConfig

O = importlib.import_module("causal_rsi.modify.orchestrate")

SCOPED = ValidationConfig(max_total_ast_nodes=16, max_node_ast_nodes=12, max_total_ops=5)
PROBES = {"p0": {"x": 0}, "p4": {"x": 4}, "p6": {"x": 6}}


@pytest.fixture(autouse=True)
def _reset_outer_budget():
    O.bind_outer_budget(None)
    try:
        yield
    finally:
        O.bind_outer_budget(None)


def _carrier(b=3):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(b))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def _three_segment_case():
    evidence = tuple(
        Evidence(f"e{i}", "history" if i == 1 else "counterexample",
                 {"x": x}, {"y": y, "z": 2 * y})
        for i, (x, y) in enumerate(((1, 4), (3, 16), (5, 21), (7, 21)), start=1)
    )
    return _carrier(3), evidence


def _linear_case():
    points = ((1, 2), (3, 5), (5, 5), (7, 13), (9, 15))
    evidence = tuple(
        Evidence(f"e{i}", "history" if i == 1 else "counterexample",
                 {"x": x}, {"y": y, "z": 2 * y})
        for i, (x, y) in enumerate(points, start=1)
    )
    return _carrier(1), evidence


def _compose(graph, evidence, *, rollback=False):
    return O.self_modify_with_decomposition(
        graph, evidence, PROBES, enabled=True, rollback_after_apply=rollback,
        validation_config=SCOPED, outer_decomposition=True,
    )


def test_r1_budget_replay_after_global_reset():
    graph, evidence = _linear_case()
    O.bind_outer_budget(16)
    trace = _compose(graph, evidence)
    assert trace.status == "decomposed_applied"
    O.bind_outer_budget(None)
    replay = O.replay_composed(trace, graph, evidence, PROBES, enabled=True)
    assert replay.to_json() == trace.to_json()


def test_r2_replay_ignores_current_ambient_budget():
    graph, evidence = _three_segment_case()
    trace = _compose(graph, evidence)
    O.bind_outer_budget(1)
    replay = O.replay_composed(trace, graph, evidence, PROBES, enabled=True)
    assert replay.to_json() == trace.to_json()


def test_r2_forward_budget_snapshot_survives_reentry(monkeypatch):
    graph, evidence = _three_segment_case()
    expected = _compose(graph, evidence)
    original = O.self_modify_once
    inner = original(graph, evidence, PROBES, enabled=True, validation_config=SCOPED)
    linear_graph, linear_evidence = _linear_case()

    def reenter(*args, **kwargs):
        O.bind_outer_budget(16)
        original(linear_graph, linear_evidence, PROBES, enabled=True,
                 validation_config=SCOPED)
        return inner

    monkeypatch.setattr(O, "self_modify_once", reenter)
    actual = O.self_modify_with_decomposition(
        graph, evidence, PROBES, enabled=True, validation_config=SCOPED,
        outer_decomposition=True,
    )
    assert actual.to_json() == expected.to_json()


def test_r3_rollback_replay_restores_flag_and_rejects_conflict():
    graph, evidence = _three_segment_case()
    trace = _compose(graph, evidence, rollback=True)
    assert trace.status == "decomposed_rolled_back"
    replay = O.replay_composed(trace, graph, evidence, PROBES, enabled=True)
    assert replay.to_json() == trace.to_json()
    with pytest.raises(ValueError, match="rollback"):
        O.replay_composed(trace, graph, evidence, PROBES, enabled=True,
                          rollback_after_apply=False)
    explicit = O.replay_composed(trace, graph, evidence, PROBES, enabled=True,
                                 rollback_after_apply=True)
    assert explicit.to_json() == trace.to_json()


def test_r4_all_public_views_are_isolated():
    graph, evidence = _three_segment_case()
    trace = _compose(graph, evidence)
    expected = trace.to_json()
    exported = trace.to_dict()
    exported["inner"]["polluted"] = True
    exported["candidates"][0]["polluted"] = True
    exported["validations"][0]["polluted"] = True
    exported["flags"]["polluted"] = True
    trace.inner_trace["polluted"] = True
    trace.decompose_candidates[0]["polluted"] = True
    trace.decompose_validations[0]["polluted"] = True
    trace.flags["polluted"] = True
    assert trace.to_json() == expected


def test_r5_config_mismatch_rejected_and_json_roundtrip_replays():
    graph, evidence = _three_segment_case()
    trace = _compose(graph, evidence)
    restored = O.ComposedTrace.from_json(trace.to_json())
    replay = O.replay_composed(restored, graph, evidence, PROBES, enabled=True)
    assert replay.to_json() == trace.to_json()
    wrong = ValidationConfig(max_total_ast_nodes=16, max_node_ast_nodes=12, max_total_ops=4)
    with pytest.raises(ValueError, match="validation_config"):
        O.replay_composed(trace, graph, evidence, PROBES, enabled=True,
                          validation_config=wrong)

    O.bind_outer_budget(16)
    default_trace = O.self_modify_with_decomposition(
        graph, evidence, PROBES, enabled=True, outer_decomposition=True)
    O.bind_outer_budget(None)
    default_replay = O.replay_composed(default_trace, graph, evidence,
                                       PROBES, enabled=True)
    assert default_replay.to_json() == default_trace.to_json()
