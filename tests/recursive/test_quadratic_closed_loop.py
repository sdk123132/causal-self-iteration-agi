"""0123/0124：V11 降阶二次统一闭环接入契约（M5-49）。

纲领坐标：Q6 前置/L2。默认路径零漂移；V11 经模块级绑定分派 quadratic 候选。
"""
from __future__ import annotations

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ValidationConfig,
    replay_modification,
    self_modify_once,
    ModificationTrace,
)
from causal_rsi.modify.compression import set_compression_enabled  # noqa: F401  (存在性)
from causal_rsi.modify.propose import bind_quadratic_propose
from causal_rsi.recursive import install_quadratic_propose_interface


SPECIAL = dict(max_total_ast_nodes=13, max_node_ast_nodes=7, max_total_ops=4)


@pytest.fixture()
def quadratic_binding():
    yield
    bind_quadratic_propose(False)


def _graph(var="x"):
    base = CausalIR([
        Node(var, "variable", (), Lit(0), {}),
        Node("y", "variable", (var,), Op("add", (Var(var), Lit(2))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])
    return install_quadratic_propose_interface(base)


def _evidence(var="x", cy=19):
    return (
        Evidence("h1", "history", {var: 1}, {"y": 3, "z": 6}),
        Evidence("c1", "counterexample", {var: 3}, {"y": cy, "z": 2 * cy}),
    )


def _probes(var="x"):
    return {"p1": {var: 5}}


def _target(var="x", a=2, c=1):
    return Op("add", (Op("mul", (Lit(a), Op("mul", (Var(var), Var(var))))), Lit(c)))


def test_default_binding_off_no_quadratic_in_loop(quadratic_binding):
    # 默认未绑定：V11 图走原 propose（无 quadratic_fit 候选）
    trace = self_modify_once(
        _graph(), _evidence(), _probes(), enabled=True,
        validation_config=ValidationConfig(**SPECIAL),
    )
    assert "quadratic_fit" not in [c.candidate_id for c in trace.candidates]


def test_bound_loop_applies_quadratic_and_matches(quadratic_binding):
    bind_quadratic_propose(True)
    trace = self_modify_once(
        _graph(), _evidence(), _probes(), enabled=True,
        validation_config=ValidationConfig(**SPECIAL),
    )
    assert trace.status == "applied"
    assert trace.candidates[0].candidate_id == "quadratic_fit"
    assert trace.final_graph.node("y").body == _target()


def test_bound_replay_zero_drift(quadratic_binding):
    bind_quadratic_propose(True)
    g = _graph()
    trace = self_modify_once(
        g, _evidence(), _probes(), enabled=True,
        validation_config=ValidationConfig(**SPECIAL),
    )
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )
    replayed = replay_modification(
        restored, g, _evidence(), _probes(), enabled=True,
        validation_config=ValidationConfig(**SPECIAL),
        expected_head_hash=trace.event_log.head_hash,
    )
    assert replayed.to_json() == trace.to_json()


def test_unbind_restores_default(quadratic_binding):
    bind_quadratic_propose(True)
    bind_quadratic_propose(False)
    trace = self_modify_once(
        _graph(), _evidence(), _probes(), enabled=True,
        validation_config=ValidationConfig(**SPECIAL),
    )
    assert "quadratic_fit" not in [c.candidate_id for c in trace.candidates]


def test_binding_rejects_non_bool():
    with pytest.raises(TypeError):
        bind_quadratic_propose(1)
