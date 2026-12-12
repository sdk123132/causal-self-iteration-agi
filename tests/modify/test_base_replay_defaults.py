"""0326/M5-192 基础 replay 默认参数恢复契约。纲领坐标：Q1/L1、Q2/L2。"""

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
)
from causal_rsi.recursive import install_readonly_recursive_interface


CUSTOM_CONFIG = ValidationConfig(
    max_total_ast_nodes=13, max_node_ast_nodes=6, max_total_ops=4
)


def variable(nid, body, inputs=()):
    return Node(nid, "variable", inputs, body, {})


def graph():
    return install_readonly_recursive_interface(CausalIR([
        variable("x", Lit(0)),
        variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
        variable("z", Op("mul", (Var("y"), Lit(2))), ("y",)),
    ]))


def evidence():
    return (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def probes():
    return {"p_minus": {"x": -1}, "p_plus": {"x": 3}}


def _restored(trace):
    return ModificationTrace.from_json(trace.to_json())


def _default_replay(trace, trusted_probes=None):
    return replay_modification(
        _restored(trace),
        graph(),
        evidence(),
        probes() if trusted_probes is None else trusted_probes,
    )


def test_applied_trace_replays_with_defaults():
    trace = self_modify_once(graph(), evidence(), probes(), enabled=True)
    assert trace.status == "applied"

    replayed = _default_replay(trace)

    assert replayed.to_json() == trace.to_json()
    assert replayed.enabled is True
    assert replayed.rollback_after_apply is False


def test_rolled_back_trace_restores_rollback_and_config():
    trace = self_modify_once(
        graph(),
        evidence(),
        probes(),
        enabled=True,
        rollback_after_apply=True,
        validation_config=CUSTOM_CONFIG,
    )
    assert trace.status == "rolled_back"

    replayed = _default_replay(trace)

    assert replayed.to_json() == trace.to_json()
    assert replayed.rollback_after_apply is True
    assert replayed.validation_config.to_dict() == CUSTOM_CONFIG.to_dict()


def test_explicit_enabled_conflict_is_rejected_precisely():
    trace = self_modify_once(graph(), evidence(), probes(), enabled=True)

    with pytest.raises(ValueError, match="replay enabled 与轨迹不符"):
        replay_modification(
            _restored(trace), graph(), evidence(), probes(), enabled=False
        )


def test_explicit_rollback_conflict_is_rejected_precisely():
    trace = self_modify_once(
        graph(), evidence(), probes(), enabled=True, rollback_after_apply=True
    )

    with pytest.raises(ValueError, match="replay rollback_after_apply 与轨迹不符"):
        replay_modification(
            _restored(trace),
            graph(),
            evidence(),
            probes(),
            rollback_after_apply=False,
        )


def test_explicit_config_conflict_is_rejected_precisely():
    trace = self_modify_once(
        graph(),
        evidence(),
        probes(),
        enabled=True,
        rollback_after_apply=True,
        validation_config=CUSTOM_CONFIG,
    )

    with pytest.raises(ValueError, match="replay validation_config 与轨迹不符"):
        replay_modification(
            _restored(trace),
            graph(),
            evidence(),
            probes(),
            validation_config=ValidationConfig(),
        )


def test_explicit_matching_values_still_replay():
    trace = self_modify_once(
        graph(),
        evidence(),
        probes(),
        enabled=True,
        rollback_after_apply=True,
        validation_config=CUSTOM_CONFIG,
    )

    replayed = replay_modification(
        _restored(trace),
        graph(),
        evidence(),
        probes(),
        enabled=True,
        rollback_after_apply=True,
        validation_config=CUSTOM_CONFIG,
    )

    assert replayed.to_json() == trace.to_json()


def test_disabled_trace_default_replay_unchanged():
    trace = self_modify_once(graph(), evidence(), probes())

    replayed = _default_replay(trace)

    assert replayed.to_json() == trace.to_json()
    assert replayed.enabled is False


def test_default_replay_still_uses_trusted_probes():
    trace = self_modify_once(
        graph(), evidence(), probes(), enabled=True, rollback_after_apply=True
    )

    with pytest.raises(ValueError, match="重放漂移"):
        _default_replay(trace, {"p_minus": {"x": -1}, "p_plus": {"x": 4}})


def test_recursive_trace_still_requires_explicit_rule_opt_in():
    trace = self_modify_once(
        graph(), evidence(), probes(), enabled=True, allow_rule_modification=True
    )

    with pytest.raises(ValueError, match="replay rule flag 与 trace schema/版本不符"):
        replay_modification(_restored(trace), graph(), evidence(), probes())


def test_explicit_parameter_types_are_checked():
    trace = _restored(self_modify_once(graph(), evidence(), probes(), enabled=True))

    with pytest.raises(TypeError, match="enabled"):
        replay_modification(
            trace, graph(), evidence(), probes(), enabled="yes"
        )
    with pytest.raises(TypeError, match="rollback_after_apply"):
        replay_modification(
            trace, graph(), evidence(), probes(), rollback_after_apply=0
        )
    with pytest.raises(TypeError, match="validation_config"):
        replay_modification(
            trace, graph(), evidence(), probes(), validation_config={}
        )
