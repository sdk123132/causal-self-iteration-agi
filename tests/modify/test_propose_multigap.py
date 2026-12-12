"""docs/0144 §3 可观测契约 C1–C6：默认关闭的 propose 多 gap 容忍（M5-70 步骤 B）。

纲领坐标：Q6 前置＋Q7；接口 L1。冻结于 docs/0144 §3：仅 propose.py 改动；
容忍开启时拟合仍只用 history＋首条 gap 的 counterexample；关闭态零漂移；
绑定入口同时写 loop._propose_fn 与 replay._propose_fn，非 bool → TypeError。
装置：目标 R(v)=2v²+1，E₂={h1,c1}，第三点 c2：v=2→R(2)=9。
"""
from __future__ import annotations

import importlib

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    detect,
    replay_modification,
    self_modify_once,
)
from causal_rsi.modify import loop as L
from causal_rsi.modify import replay as R
from causal_rsi.modify.propose import _quadratic_dispatch, bind_quadratic_propose, propose
from causal_rsi.modify.rule import _quadratic_target_enabled
from causal_rsi.recursive import (
    install_executable_propose_interface,
    install_quadratic_propose_interface,
)

# 包 __init__ 导出了同名函数 propose，故用 importlib 取模块对象。
P = importlib.import_module("causal_rsi.modify.propose")

SPECIAL = dict(max_total_ast_nodes=13, max_node_ast_nodes=7, max_total_ops=4)
V11_IDS = ["quadratic_fit", "counterexample_offset", "affine_fit"]


@pytest.fixture()
def reset_bindings():
    yield
    bind_quadratic_propose(False)
    reset = getattr(P, "bind_multi_gap_tolerance", None)
    if callable(reset):
        # 默认已升为 True（owner 2026-11-24 批准，docs/0246）；恢复默认而非硬编码 False
        reset(True)


def _base(var="x"):
    return CausalIR([
        Node(var, "variable", (), Lit(0), {}),
        Node("y", "variable", (var,), Op("add", (Var(var), Lit(2))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def _graph_v6():
    return install_executable_propose_interface(
        _base(), allow_multiplicative_target=True, affine_target_enabled=True,
        covered_counterexample_monotonic=True,
    )


def _graph_v11():
    return install_quadratic_propose_interface(_base())


def _evidence():
    # 目标 R(v)=2v²+1（a=2, c=1）：R(1)=3, R(3)=19, R(2)=9；z=2y
    return (
        Evidence("h1", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c1", "counterexample", {"x": 3}, {"y": 19, "z": 38}),
    ), Evidence("c2", "counterexample", {"x": 2}, {"y": 9, "z": 18})


def _target():
    return Op("add", (Op("mul", (Lit(2), Op("mul", (Var("x"), Var("x"))))), Lit(1)))


def _probes():
    return {"p1": {"x": 5}}


def _two_gaps(graph, evidence):
    gaps = detect(graph, evidence)
    assert [g.evidence_id for g in gaps] == ["c1", "c2"]
    return gaps


def _json(candidates):
    return [c.to_json() for c in candidates]


def _run(graph, evidence, cfg):
    return self_modify_once(
        graph, evidence, _probes(), enabled=True, rollback_after_apply=False,
        allow_rule_modification=False, validation_config=cfg,
    )


# ---------- C1 容忍关闭 ----------

def test_c1a_off_propose_and_dispatch_reject_two_gaps_and_bindings_are_default(reset_bindings):
    e2, c2 = _evidence()
    ev3 = (*e2, c2)
    # 默认已升为 True：本用例改为显式关闭后断言 off 态行为（docs/0246）
    P.bind_multi_gap_tolerance(False)
    g6, g11 = _graph_v6(), _graph_v11()
    gaps6, gaps11 = _two_gaps(g6, ev3), _two_gaps(g11, ev3)
    with pytest.raises(ValueError, match="M1 最小 propose 恰好支持一个 DetectionGap"):
        propose(g6, gaps6, ev3)
    with pytest.raises(ValueError, match="M1 最小 propose 恰好支持一个 DetectionGap"):
        _quadratic_dispatch(g11, gaps11, ev3)
    bind_quadratic_propose(False)
    assert L._propose_fn is propose and R._propose_fn is propose
    bind_quadratic_propose(True)
    assert L._propose_fn is _quadratic_dispatch and R._propose_fn is _quadratic_dispatch
    # 关闭态 E₃ 闭环仍 propose_failed（复现 docs/0142 P2），不进入 validate
    tr6 = _run(g6, ev3, ValidationConfig())
    assert tr6.status == "propose_failed"
    assert [g.evidence_id for g in tr6.gaps] == ["c1", "c2"]
    assert tr6.candidates == () and tr6.validations == ()
    tr11 = _run(g11, ev3, ValidationConfig(**SPECIAL))
    assert tr11.status == "propose_failed"
    assert [g.evidence_id for g in tr11.gaps] == ["c1", "c2"]


def test_c1b_bind_off_keeps_binding_objects_identical(reset_bindings):
    bind_multi_gap_tolerance = P.bind_multi_gap_tolerance
    bind_quadratic_propose(False)
    bind_multi_gap_tolerance(False)
    assert L._propose_fn is propose and R._propose_fn is propose
    bind_quadratic_propose(True)
    bind_multi_gap_tolerance(False)
    assert L._propose_fn is _quadratic_dispatch and R._propose_fn is _quadratic_dispatch
    # 开→关：绑定对象回到调用前
    bind_multi_gap_tolerance(True)
    assert L._propose_fn is _quadratic_dispatch and R._propose_fn is _quadratic_dispatch
    bind_multi_gap_tolerance(False)
    assert L._propose_fn is _quadratic_dispatch and R._propose_fn is _quadratic_dispatch
    bind_quadratic_propose(False)
    bind_multi_gap_tolerance(True)
    assert L._propose_fn is propose and R._propose_fn is propose
    bind_multi_gap_tolerance(False)
    assert L._propose_fn is propose and R._propose_fn is propose


# ---------- C2 容忍开启、v6 图 ----------

def test_c2_on_v6_two_gap_candidates_equal_single_gap_byte_for_byte(reset_bindings):
    bind_multi_gap_tolerance = P.bind_multi_gap_tolerance
    e2, c2 = _evidence()
    ev3 = (*e2, c2)
    before = [e.to_dict() for e in ev3]
    g6 = _graph_v6()
    gaps = _two_gaps(g6, ev3)
    bind_multi_gap_tolerance(True)
    two = propose(g6, gaps, ev3)
    one = propose(g6, gaps[:1], ev3)
    only_e2 = propose(g6, gaps[:1], e2)
    assert len(two) >= 1
    assert _json(two) == _json(one) == _json(only_e2)
    assert "quadratic_fit" not in [c.candidate_id for c in two]
    assert [e.to_dict() for e in ev3] == before            # 证据未被过滤或改写
    # 「首条 gap」唯一由顺序决定（_checked_evidence 按 eid 排序，detect.py:88）：
    # 第三点取 eid "a2"（排在 c1 之前）时首条 gap 变为 a2，候选随之改变。
    a2 = Evidence("a2", "counterexample", {"x": 2}, {"y": 9, "z": 18})
    reordered = detect(g6, (e2[0], e2[1], a2))
    assert [g.evidence_id for g in reordered] == ["a2", "c1"]
    first_is_a2 = propose(g6, reordered, (e2[0], e2[1], a2))
    assert _json(first_is_a2) != _json(two)
    assert _json(first_is_a2) == _json(propose(g6, reordered[:1], (e2[0], a2)))
    assert _json(two) == _json(propose(g6, reordered[1:], e2))
    # 容忍开启但零 gap 仍拒绝
    with pytest.raises(ValueError, match="DetectionGap"):
        propose(g6, (), ev3)


# ---------- C3 容忍开启、V11 图（二次绑定开） ----------

def test_c3_on_v11_quadratic_binding_candidates_equal_single_gap(reset_bindings):
    bind_multi_gap_tolerance = P.bind_multi_gap_tolerance
    e2, c2 = _evidence()
    ev3 = (*e2, c2)
    g11 = _graph_v11()
    gaps = _two_gaps(g11, ev3)
    bind_quadratic_propose(True)
    bind_multi_gap_tolerance(True)
    assert L._propose_fn is _quadratic_dispatch and R._propose_fn is _quadratic_dispatch
    two = _quadratic_dispatch(g11, gaps, ev3)
    one = _quadratic_dispatch(g11, gaps[:1], ev3)
    assert [c.candidate_id for c in two] == V11_IDS
    assert _json(two) == _json(one) == _json(_quadratic_dispatch(g11, gaps[:1], e2))
    assert _json(L._propose_fn(g11, gaps, ev3)) == _json(two)
    assert _json(R._propose_fn(g11, gaps, ev3)) == _json(two)


# ---------- C4 容忍开启、E₃ 闭环 ----------

def test_c4_on_e3_closed_loop_v6_rejected_v11_applied(reset_bindings):
    bind_multi_gap_tolerance = P.bind_multi_gap_tolerance
    e2, c2 = _evidence()
    ev3 = (*e2, c2)
    # 默认已升为 True：本用例改为显式关闭后断言 off 态行为（docs/0246）
    P.bind_multi_gap_tolerance(False)
    g6, g11 = _graph_v6(), _graph_v11()
    bind_multi_gap_tolerance(True)
    # v6：进入 validate；两候选均被 explanatory_power/counterexample_not_explained 拒绝，失配证据为 c2
    tr6 = _run(g6, ev3, ValidationConfig())
    assert tr6.status == "no_valid_candidate"
    assert [g.evidence_id for g in tr6.gaps] == ["c1", "c2"]
    assert len(tr6.candidates) >= 1 and len(tr6.validations) == len(tr6.candidates)
    for rep in tr6.validations:
        assert not rep.passed
        ep = [g for g in rep.gates if g.name == "explanatory_power"]
        assert len(ep) == 1 and ep[0].reason == "counterexample_not_explained"
        assert ep[0].detail["missing"] == ["y", "z"]
        assert ep[0].detail["coverage"]["c1"]["after"] == ["y", "z"]
        assert ep[0].detail["coverage"]["c2"]["after"] == []
    # V11：applied，gap 顺序 [c1, c2]，最终体等于目标
    bind_quadratic_propose(True)
    tr11 = _run(g11, ev3, ValidationConfig(**SPECIAL))
    assert tr11.status == "applied"
    assert [g.evidence_id for g in tr11.gaps] == ["c1", "c2"]
    assert tr11.final_graph.node("y").body == _target()


# ---------- C5 容忍开启、E₃：replay 零漂移 ----------

def test_c5_on_e3_replay_zero_drift_both_systems(reset_bindings):
    bind_multi_gap_tolerance = P.bind_multi_gap_tolerance
    e2, c2 = _evidence()
    ev3 = (*e2, c2)
    # 默认已升为 True：本用例改为显式关闭后断言 off 态行为（docs/0246）
    P.bind_multi_gap_tolerance(False)
    g6, g11 = _graph_v6(), _graph_v11()
    bind_multi_gap_tolerance(True)
    tr6 = _run(g6, ev3, ValidationConfig())
    bind_quadratic_propose(True)
    tr11 = _run(g11, ev3, ValidationConfig(**SPECIAL))
    for tr, g, cfg in ((tr6, g6, ValidationConfig()), (tr11, g11, ValidationConfig(**SPECIAL))):
        restored = ModificationTrace.from_json(
            tr.to_json(), expected_head_hash=tr.event_log.head_hash
        )
        replayed = replay_modification(
            restored, g, ev3, _probes(), enabled=True, rollback_after_apply=False,
            validation_config=cfg, allow_rule_modification=False,
            expected_head_hash=tr.event_log.head_hash,
        )
        assert replayed.to_json() == tr.to_json()


# ---------- C6 非二次目标走 propose 分支；非 bool → TypeError ----------

def test_c6_on_non_quadratic_target_uses_propose_branch_and_rejects_non_bool(reset_bindings):
    bind_multi_gap_tolerance = P.bind_multi_gap_tolerance
    e2, c2 = _evidence()
    ev3 = (*e2, c2)
    g6 = _graph_v6()
    gaps = _two_gaps(g6, ev3)
    bind_quadratic_propose(True)
    bind_multi_gap_tolerance(True)
    assert not _quadratic_target_enabled(g6)
    via_binding = L._propose_fn(g6, gaps, ev3)
    assert "quadratic_fit" not in [c.candidate_id for c in via_binding]
    assert _json(via_binding) == _json(propose(g6, gaps[:1], ev3))
    assert _json(via_binding) != _json(propose(g6, gaps[::-1][:1], (e2[0], c2)))
    for bad in (1, 0, "yes", None):
        with pytest.raises(TypeError):
            bind_multi_gap_tolerance(bad)
    assert L._propose_fn is _quadratic_dispatch and R._propose_fn is _quadratic_dispatch
