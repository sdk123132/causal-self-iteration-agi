"""0416/0417：M2 迭代加深策略契约（docs/0416 §3.2，移植 0410/0412 探针行为）。

先红后绿：src/causal_rsi/modify/deepen.py 集成前本文件 ImportError 红。
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from causal_rsi.ir.expr import expr_from_dict
from causal_rsi.ir.graph import CausalIR
from causal_rsi.modify.deepen import DEFAULT_SCAN_POINTS, deepening_proposer
from causal_rsi.modify.discriminate import discriminating_proposer
from causal_rsi.modify.detect import detect
from causal_rsi.modify.evidence import Evidence
from causal_rsi.modify.loop import self_modify_once
from causal_rsi.modify.propose import CandidatePatch, _quadratic_dispatch, bind_quadratic_propose, propose
from causal_rsi.modify.validate import ValidationConfig

import causal_rsi.modify.loop as loop_mod
import causal_rsi.modify.replay as replay_mod
from causal_rsi.modify.replay import replay_modification

ROOT = Path(__file__).resolve().parents[2]


def lit(v):
    return {"type": "lit", "value": v}


def var(n):
    return {"type": "var", "name": n}


def op(n, *a):
    return {"type": "op", "op": n, "args": list(a)}


def node(nid, inputs, body):
    return {"nid": nid, "kind": "variable", "inputs": inputs, "body": body, "meta": {}}


V11 = {"interface": "propose", "read_only": False, "semantics": "ordered_template_v2",
       "version": 11, "quadratic_target_enabled": True}
CONFIG = ValidationConfig(24, 19, 10)
PROBES = {"probe_a": {"r": 3}, "probe_b": {"r": 4}}

TRUTH = op("add", op("mul", lit(1), op("mul", op("mul", op("mul", var("r"), var("r")), var("r")), var("r"))), lit(2))
WRONG = op("add", op("mul", var("r"), lit(-24)), lit(2))


def build(m_body, with_node):
    nodes = [node("r", [], lit(0)), node("m", ["r"], m_body),
             node("y", ["m"], op("add", var("m"), lit(3)))]
    if with_node:
        nodes = nodes + [{"nid": "propose", "kind": "rule", "inputs": [],
                          "body": {"type": "lit",
                                   "value": "quadratic_fit,counterexample_offset,affine_fit"},
                          "meta": {**V11}}]
    return CausalIR.from_dict({"nodes": nodes})


TRUE_G = build(TRUTH, False)
WRONG_G = build(WRONG, True)
HISTORY = Evidence("dh", "history", {"r": 0}, {"m": 2, "r": 0, "y": 5})
COUNTER = Evidence("dc", "counterexample", {"r": -2}, {"m": 18, "r": -2, "y": 21})
EVIDENCE = (HISTORY, COUNTER)
GAPS = detect(WRONG_G, EVIDENCE)


def make_env(true_graph, ledger):
    def intervention_fn(point):
        key = tuple(sorted(point.items()))
        if key in ledger:
            return ledger[key]
        from causal_rsi.reason.intervene import intervene
        values = intervene(true_graph, point).values
        ledger[key] = values
        return values
    return intervention_fn


def composed_m1(fn):
    """D5 fixture 的 M1（一级判别）：quad trio + slope-anchored cubic + reduced quartic。"""
    base_extended = _quadratic_dispatch

    def extended(graph, gaps, evidence):
        base_candidates = base_extended(graph, gaps, evidence)
        gap = gaps[0]
        target = graph.node(gap.target)
        input_id = target.inputs[0]
        counter = next(e for e in evidence if e.role == "counterexample")
        hist = next(e for e in evidence if e.role == "history")
        y1 = Fraction(hist.expected[gap.target])
        y2 = Fraction(counter.expected[gap.target])
        x2 = Fraction(counter.observations[input_id])
        b = (y2 - y1) / (x2 ** 4)
        k_slope = target.body.args[0].args[1].value

        def num(f):
            return int(f) if f.denominator == 1 else float(f)

        s_body = op("add", op("add", op("add", op("mul", lit(num(5 * b)),
                                                  op("mul", op("mul", var(input_id), var(input_id)), var(input_id))),
                                        op("mul", lit(num(2 * b)), op("mul", var(input_id), var(input_id)))),
                              op("mul", lit(num(k_slope)), var(input_id))), lit(num(y1)))
        q4_body = op("add", op("mul", lit(num(b)),
                               op("mul", op("mul", op("mul", var(input_id), var(input_id)), var(input_id)), var(input_id))),
                     lit(num(y1)))
        return base_candidates + (
            CandidatePatch("slope_anchored_cubic_fit", gap.target, expr_from_dict(s_body)),
            CandidatePatch("reduced_quartic_fit", gap.target, expr_from_dict(q4_body)),
        )

    return discriminating_proposer(fn, candidate_source=extended, points=(3, 4))


def test_default_scan_points():
    assert DEFAULT_SCAN_POINTS == (5, 4)


def test_separation_at_first_scan_point():
    ledger = {}
    m1 = composed_m1(make_env(TRUE_G, ledger))
    m2 = deepening_proposer(m1, make_env(TRUE_G, ledger))
    candidates = m2(WRONG_G, GAPS, EVIDENCE)
    # M1 提交错误 S（与 Q4 在 {0,-2,3,4} 一致）；M2 在点 5 分离 → Q4 提前
    assert [c.candidate_id for c in candidates][0] == "reduced_quartic_fit"
    # 共享台账：点3（M1 判别）+ 点5（M2 加深）
    assert len(ledger) == 2 and (("r", 3),) in ledger and (("r", 5),) in ledger


def test_single_match_at_scan_point_separates():
    from causal_rsi.reason.predict import predict
    from causal_rsi.modify.projection import variable_projection

    def env_truth(point):
        return predict(variable_projection(TRUE_G), point).values

    # 点 5 上恰一候选（Q4）匹配真值 → 分离（机制正确行为）
    m1 = composed_m1(make_env(TRUE_G, {}))
    out = deepening_proposer(m1, env_truth, scan_points=(5, 4))(WRONG_G, GAPS, EVIDENCE)
    assert [c.candidate_id for c in out][0] == "reduced_quartic_fit"


def test_none_match_fallback():
    def env_none(point):
        return {"m": 10 ** 9, "r": point["r"], "y": 10 ** 9}

    m1 = composed_m1(make_env(TRUE_G, {}))
    base = m1(WRONG_G, GAPS, EVIDENCE)
    out = deepening_proposer(m1, env_none)(WRONG_G, GAPS, EVIDENCE)
    assert [c.candidate_id for c in out] == [c.candidate_id for c in base]


def test_scan_exhausted_fallback():
    # 扫描点 (0,-2) 上多候选一致（证据点全候选覆盖）→ 无恰一分离 → 耗尽 → 原序
    from causal_rsi.reason.predict import predict
    from causal_rsi.modify.projection import variable_projection

    def env_truth(point):
        return predict(variable_projection(TRUE_G), point).values

    m1 = composed_m1(make_env(TRUE_G, {}))
    base = m1(WRONG_G, GAPS, EVIDENCE)
    out = deepening_proposer(m1, env_truth, scan_points=(0, -2))(WRONG_G, GAPS, EVIDENCE)
    assert [c.candidate_id for c in out] == [c.candidate_id for c in base]


def test_int_float_match():
    ledger = {}

    def env_float(point):
        inner = make_env(TRUE_G, ledger)(point)
        return {k: float(v) if isinstance(v, int) else v for k, v in inner.items()}

    m1 = composed_m1(make_env(TRUE_G, {}))
    out = deepening_proposer(m1, env_float)(WRONG_G, GAPS, EVIDENCE)
    assert [c.candidate_id for c in out][0] == "reduced_quartic_fit"


def test_type_rejections():
    with pytest.raises(TypeError):
        deepening_proposer(None, lambda p: {"m": 1})
    with pytest.raises(TypeError):
        deepening_proposer(lambda p: {"m": 1}, lambda p: {"m": 1}, scan_points="xy")


def test_composition_integration_replay_and_restore():
    ledger = {}
    m1 = composed_m1(make_env(TRUE_G, ledger))
    m2 = deepening_proposer(m1, make_env(TRUE_G, ledger))
    bind_quadratic_propose(True)
    loop_mod._propose_fn = m2
    replay_mod._propose_fn = m2
    try:
        trace = self_modify_once(WRONG_G, EVIDENCE, PROBES, enabled=True,
                                 rollback_after_apply=True, validation_config=CONFIG)
        assert len(ledger) == 2  # 点3（M1）+ 点5（M2 加深）
        replayed = replay_modification(trace, WRONG_G, EVIDENCE, PROBES, validation_config=CONFIG)
        assert len(ledger) == 2  # memoized 回调零新增
    finally:
        bind_quadratic_propose(False)
        loop_mod._propose_fn = propose
        replay_mod._propose_fn = propose
    assert replayed.to_json() == trace.to_json()
    assert trace.applied_graph.node("m").body.to_dict() == TRUTH
    assert trace.status == "rolled_back"
    assert loop_mod._propose_fn is propose
    assert replay_mod._propose_fn is propose
