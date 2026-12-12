"""M5-151 契约：外层编排并入 L2 候选（docs/0251）。先红后绿。"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var  # noqa: E402
from causal_rsi.modify import Evidence  # noqa: E402
from causal_rsi.modify.validate import ValidationConfig  # noqa: E402
from causal_rsi.reason import predict  # noqa: E402

O = importlib.import_module("causal_rsi.modify.orchestrate")
P = importlib.import_module("causal_rsi.modify.propose")


@pytest.fixture(autouse=True)
def _clean_propose_state():
    """顺序无关：本文件所有用例先复位到默认态（多 gap True、二次关闭）。

    实测 `test_b3b_e3_cost.py` 跑完会留下 `_MULTI_GAP_TOLERANCE is False`，
    这会让三段世界退回 `propose_failed`，与本单元断言的前提不符（docs/0256）。
    """
    P.bind_quadratic_propose(False)
    P.bind_multi_gap_tolerance(True)
    try:
        yield
    finally:
        P.bind_quadratic_propose(False)
        P.bind_multi_gap_tolerance(True)

SCOPED = ValidationConfig(max_total_ast_nodes=16, max_node_ast_nodes=12, max_total_ops=5)
PROBES = {"p0": {"x": 0}, "p9": {"x": 9}}
HELDOUT = (2, 4, 6)
SEEDS = (101, 103, 107)


def _carrier(b=3):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(b))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def _world(c, x):
    if x < 2:
        return c[0]
    if x < 4:
        return c[1]
    return c[2]


def _evidence(c):
    return tuple(
        Evidence(f"e{i}", "history" if i == 1 else "counterexample",
                 {"x": x}, {"y": _world(c, x), "z": 2 * _world(c, x)})
        for i, x in enumerate((1, 3, 5, 7), start=1)
    )


def _errs(graph, c):
    return sum(int(abs(predict(graph, {"x": x}).values["y"] - _world(c, x))) for x in HELDOUT)


def _case(seed):
    b = 3 + (seed % 7)
    c = (1 + b, 11 + seed % 5, 21 + seed % 3)
    return _carrier(b), _evidence(c), c


# ---------- H2：默认关闭 + 关闭态同一对象 ----------

def test_h2_default_off():
    assert O._OUTER_DECOMPOSITION is False


def test_h2_off_returns_same_object(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(O, "self_modify_once", lambda *a, **k: sentinel)
    graph, ev, _c = _case(101)
    assert O.self_modify_with_decomposition(graph, ev, PROBES, enabled=True) is sentinel


# ---------- C1／C2：接管、选 l2、误差归零 ----------
# docs/0255 收窄触发：原门槛不成立时，仅当 L1 全不过、L2 有通过才接管。

@pytest.mark.parametrize("seed", SEEDS)
def test_c1_c2_takeover_and_zero_error(seed):
    graph, ev, c = _case(seed)
    composed = O.self_modify_with_decomposition(
        graph, ev, PROBES, enabled=True, validation_config=SCOPED, outer_decomposition=True)
    assert composed.status == "decomposed_applied", (seed, composed.status, composed.failure_reason)
    assert str(composed.passed_candidate_id).startswith("l2_"), composed.passed_candidate_id
    applied = CausalIR.from_json(composed.applied_graph)
    assert _errs(applied, c) == 0


# ---------- C3：回放一致 ----------

@pytest.mark.parametrize("seed", SEEDS)
def test_c3_replay_matches(seed):
    graph, ev, _c = _case(seed)
    composed = O.self_modify_with_decomposition(
        graph, ev, PROBES, enabled=True, validation_config=SCOPED, outer_decomposition=True)
    replay = O.replay_composed(composed, graph, ev, PROBES, enabled=True, validation_config=SCOPED)
    assert replay.to_json() == composed.to_json()


# 注：单 gap 世界（reason=counterexample_not_explained）在**原 A1 门槛**下就会接管，
# 这是 0173 既有契约，不是本单元新触发的外溢；故不设“单 gap 不得接管”的守门测试。


# ---------- R1：判据只被调一次（去重契约） ----------
def test_r1_gate_called_once(monkeypatch):
    graph, ev, _c = _case(101)
    calls = {"n": 0}
    orig = O._should_take_over

    def counting(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(O, "_should_take_over", counting)
    composed = O.self_modify_with_decomposition(
        graph, ev, PROBES, enabled=True, validation_config=SCOPED, outer_decomposition=True)
    assert composed.status == "decomposed_applied"
    assert calls["n"] == 1, calls["n"]


# ---------- P1：候选只造一次（docs/0283） ----------
def test_p1_nested_called_once(monkeypatch):
    graph, ev, _c = _case(101)
    calls = {"n": 0}
    orig = O.decompose_nested

    def counting(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(O, "decompose_nested", counting)
    composed = O.self_modify_with_decomposition(
        graph, ev, PROBES, enabled=True, validation_config=SCOPED, outer_decomposition=True)
    assert composed.status == "decomposed_applied"
    assert calls["n"] == 1, calls["n"]


# ---------- M5-178：局部预算（乙）与 predict 缓存（甲） ----------

LINEAR_POINTS = ((1, 2), (3, 5), (5, 5), (7, 13), (9, 15))


def _linear_case():
    from causal_rsi.modify import Evidence as _Ev
    ev = tuple(_Ev(f"e{i}", "history" if i == 1 else "counterexample",
                   {"x": x}, {"y": y, "z": 2 * y})
               for i, (x, y) in enumerate(LINEAR_POINTS, start=1))
    return _carrier(1), ev


def _linear_truth(x):
    return 2 * x if x < 2 else (5 if x < 6 else x + 6)


def test_a1_default_budget_blocks_linear():
    assert O._OUTER_MAX_NODE_AST is None
    g, ev = _linear_case()
    tr = O.self_modify_with_decomposition(
        g, ev, PROBES, enabled=True, validation_config=SCOPED, outer_decomposition=True)
    assert isinstance(tr, O.ComposedTrace)
    assert tr.status == "decomposed_rejected"
    assert tr.passed_candidate_id is None
    assert CausalIR.from_json(tr.final_graph) == g
    assert tr.decompose_validations
    assert not any(
        all(gate["passed"] for gate in report["gates"])
        for report in tr.decompose_validations
    )


def test_a2_local_budget_16_unblocks_linear():
    g, ev = _linear_case()
    O.bind_outer_budget(16)
    try:
        composed = O.self_modify_with_decomposition(
            g, ev, PROBES, enabled=True, validation_config=SCOPED, outer_decomposition=True)
        assert composed.status == "decomposed_applied", composed.status
        assert composed.passed_candidate_id == "l2_2_6", composed.passed_candidate_id
        applied = CausalIR.from_json(composed.applied_graph)
        err = sum(int(abs(predict(applied, {"x": x}).values["y"] - _linear_truth(x))) for x in HELDOUT)
        assert err == 0, err
    finally:
        O.bind_outer_budget(None)
    assert O._OUTER_MAX_NODE_AST is None


def test_b2_cache_reduces_predict_executions():
    import sys as _sys
    from causal_rsi.reason import predict as _predict  # noqa: F401

    graph, ev, _c = _case(101)
    target = importlib.import_module("causal_rsi.reason.predict").predict.__code__
    hits = {"n": 0}

    def prof(frame, event, arg):
        if event == "call" and frame.f_code is target:
            hits["n"] += 1

    prev = _sys.getprofile()
    _sys.setprofile(prof)
    try:
        composed = O.self_modify_with_decomposition(
            graph, ev, PROBES, enabled=True, validation_config=SCOPED, outer_decomposition=True)
    finally:
        _sys.setprofile(prev)
    assert composed.status == "decomposed_applied"
    assert hits["n"] < 146, hits["n"]


def test_b3_restore_on_exception(monkeypatch):
    V = importlib.import_module("causal_rsi.modify.validate")

    original = V.predict
    graph, ev, _c = _case(101)

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(V, "validate", boom)
    with pytest.raises(RuntimeError):
        O.self_modify_with_decomposition(
            graph, ev, PROBES, enabled=True, validation_config=SCOPED, outer_decomposition=True)
    assert V.predict is original


def test_b4_restore_after_replay():
    V = importlib.import_module("causal_rsi.modify.validate")

    graph, ev, _c = _case(101)
    composed = O.self_modify_with_decomposition(
        graph, ev, PROBES, enabled=True, validation_config=SCOPED, outer_decomposition=True)
    O.replay_composed(composed, graph, ev, PROBES, enabled=True, validation_config=SCOPED)
    assert V.predict is importlib.import_module("causal_rsi.reason.predict").predict


# ---------- Q2：min-AST 修 L1 过拟合（docs/0305） ----------

def _overfit_case():
    from causal_rsi.modify import Evidence as _Ev
    pts = ((1, 4), (3, 16), (5, 21), (7, 21))
    ev = tuple(_Ev(f"e{i}", "history" if i == 1 else "counterexample",
                   {"x": x}, {"y": y, "z": 2 * y})
               for i, (x, y) in enumerate(pts, start=1))
    return _carrier(3), ev


def _overfit_truth(x):
    return 4 if x < 2 else (16 if x < 4 else 21)


def test_q2_min_ast_fixes_l1_overfit():
    graph, ev = _overfit_case()
    composed = O.self_modify_with_decomposition(
        graph, ev, PROBES, enabled=True, validation_config=SCOPED, outer_decomposition=True)
    assert composed.status == "decomposed_applied", composed.status
    assert composed.passed_candidate_id == "l2_2_4", composed.passed_candidate_id
    applied = CausalIR.from_json(composed.applied_graph)
    err = sum(int(abs(predict(applied, {"x": x}).values["y"] - _overfit_truth(x))) for x in HELDOUT)
    assert err == 0, err

