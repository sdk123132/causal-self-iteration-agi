"""0123/0124：方案C降阶二次族 quadratic_fit 契约（M5-47）。

纲领坐标：Q6 前置/L2。V11 旗标默认关闭；quadratic_fit 两点拟合＋优先；
独立候选函数 _propose_reduced_quadratic（统一 propose 主路径零修改，旧成本锚点零漂移）。
"""
from __future__ import annotations

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import Evidence, ValidationConfig, detect, validate
from causal_rsi.modify.propose import _propose_reduced_quadratic
from causal_rsi.recursive import (
    install_executable_propose_interface,
    install_quadratic_propose_interface,
)


SPECIAL = dict(max_total_ast_nodes=13, max_node_ast_nodes=7, max_total_ops=4)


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


def _gap_and_target(g, ev):
    gaps = detect(g, ev)
    target = g.node(gaps[0].target)
    histories = [e for e in ev if e.role == "history"]
    counter = next(e for e in ev if e.eid == gaps[0].evidence_id)
    return gaps[0], target, histories[0], counter


def test_v11_meta_and_flag():
    g = _graph()
    assert g.node("propose").meta["version"] == 11
    assert g.node("propose").meta["quadratic_target_enabled"] is True
    # 默认路径（旧安装函数）不得含 quadratic：新机制默认关闭
    g0 = install_executable_propose_interface(
        CausalIR([
            Node("x", "variable", (), Lit(0), {}),
            Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(2))), {}),
            Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
        ]),
        allow_multiplicative_target=True,
    )
    assert g0.node("propose").meta.get("quadratic_target_enabled") is not True
    assert g0.node("propose").meta["version"] != 11
    # V11 只接受冻结顺序
    with pytest.raises(ValueError):
        install_quadratic_propose_interface(
            CausalIR([Node("x", "variable", (), Lit(0), {})]),
            order="counterexample_offset,affine_fit",
        )


def test_quadratic_candidate_two_point_fit_and_priority():
    g = _graph()
    ev = _evidence()
    gap, target, hist, counter = _gap_and_target(g, ev)
    cands = _propose_reduced_quadratic(gap, target, hist, counter)
    ids = [c.candidate_id for c in cands]
    assert ids[0] == "quadratic_fit"  # 优先
    assert set(ids) == {"quadratic_fit", "counterexample_offset", "affine_fit"}
    q = cands[0]
    expected = Op("add", (Op("mul", (Lit(2), Op("mul", (Var("x"), Var("x"))))), Lit(1)))
    assert q.body == expected  # a=2,c=1 (cy=19)


def test_quadratic_candidate_passes_four_gates():
    g = _graph()
    ev = _evidence()
    gap, target, hist, counter = _gap_and_target(g, ev)
    cands = _propose_reduced_quadratic(gap, target, hist, counter)
    q = cands[0]
    report = validate(g, q, ev, _probes(), ValidationConfig(**SPECIAL))
    assert report.passed, [gate.reason for gate in report.gates]


def test_quadratic_default_budget_g4_rejected():
    g = _graph()
    ev = _evidence()
    gap, target, hist, counter = _gap_and_target(g, ev)
    q = _propose_reduced_quadratic(gap, target, hist, counter)[0]
    report = validate(g, q, ev, _probes(), ValidationConfig())
    assert not report.passed  # 默认预算 (11,5,3) 容不下 13 节点


def test_quadratic_singular_rejected():
    g = _graph()
    ev = (
        Evidence("h1", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c1", "counterexample", {"x": -1}, {"y": 3, "z": 6}),
    )
    gap, target, hist, counter = _gap_and_target(g, ev)
    with pytest.raises(ValueError, match="平方不得相同"):
        _propose_reduced_quadratic(gap, target, hist, counter)


def test_quadratic_multi_input_rejected():
    g = _graph()
    ev = _evidence()
    gap, target, hist, counter = _gap_and_target(g, ev)
    # 伪造双输入 target
    fake = Node("y", "variable", ("x", "w"), Op("add", (Var("x"), Lit(2))), {})
    with pytest.raises(ValueError, match="单输入"):
        _propose_reduced_quadratic(gap, fake, hist, counter)
