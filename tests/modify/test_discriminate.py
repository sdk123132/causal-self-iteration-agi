"""0404/0405：主动判别候选源契约（docs/0404 §3.2，移植 m7_4i_21_discriminate_checks 18 项）。

先红后绿：src/causal_rsi/modify/discriminate.py 集成前本文件 ImportError 红。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from causal_rsi.ir.graph import CausalIR
from causal_rsi.modify.detect import detect
from causal_rsi.modify.evidence import Evidence
from causal_rsi.modify.loop import self_modify_once
from causal_rsi.modify.propose import _quadratic_dispatch, bind_quadratic_propose, propose
from causal_rsi.modify.validate import ValidationConfig

import causal_rsi.modify.loop as loop_mod
import causal_rsi.modify.replay as replay_mod
from causal_rsi.modify.replay import replay_modification

from causal_rsi.modify.discriminate import DEFAULT_DISCRIMINATION_POINTS, discriminating_proposer

ROOT = Path(__file__).resolve().parents[2]


def lit(v):
    return {"type": "lit", "value": v}


def var(n):
    return {"type": "var", "name": n}


def op(name, *args):
    return {"type": "op", "op": name, "args": list(args)}


def node(nid, inputs, body):
    return {"nid": nid, "kind": "variable", "inputs": inputs, "body": body, "meta": {}}


V11 = {"interface": "propose", "read_only": False, "semantics": "ordered_template_v2",
       "version": 11, "quadratic_target_enabled": True}


def family(truth_body, wrong_body):
    def mk(m_body, with_node):
        nodes = [node("r", [], lit(0)), node("m", ["r"], m_body),
                 node("y", ["m"], op("add", var("m"), lit(3)))]
        if with_node:
            nodes = nodes + [{"nid": "propose", "kind": "rule", "inputs": [],
                              "body": {"type": "lit",
                                       "value": "quadratic_fit,counterexample_offset,affine_fit"},
                              "meta": {**V11}}]
        return CausalIR.from_dict({"nodes": nodes})
    return mk(truth_body, False), mk(wrong_body, True)


def make_env(true_graph, calls):
    def intervention_fn(point):
        from causal_rsi.reason.intervene import intervene
        calls.append(dict(point))
        return intervene(true_graph, point).values
    return intervention_fn


TRUE_G, WRONG_G = family(op("add", op("mul", var("r"), lit(3)), lit(2)),
                         op("add", op("mul", var("r"), lit(5)), lit(2)))
HISTORY = Evidence("fh", "history", {"r": 0}, {"m": 2, "r": 0, "y": 5})
COUNTER = Evidence("fc", "counterexample", {"r": -2}, {"m": -4, "r": -2, "y": -1})
EVIDENCE = (HISTORY, COUNTER)
CONFIG = ValidationConfig(13, 7, 4)
PROBES = {"probe_a": {"r": 3}, "probe_b": {"r": 4}}
GAPS = detect(WRONG_G, EVIDENCE)
TRUE_BODY = op("add", op("mul", var("r"), lit(3)), lit(2))


def _run_under_binding(source):
    bind_quadratic_propose(True)
    loop_mod._propose_fn = source
    replay_mod._propose_fn = source
    try:
        return self_modify_once(WRONG_G, EVIDENCE, PROBES, enabled=True,
                                rollback_after_apply=True, validation_config=CONFIG)
    finally:
        bind_quadratic_propose(False)
        loop_mod._propose_fn = propose
        replay_mod._propose_fn = propose


def test_no_rivalry_no_intervention():
    calls = []
    single = discriminating_proposer(make_env(TRUE_G, calls),
                                     candidate_source=lambda g, gp, ev: _quadratic_dispatch(g, gp, ev)[:1])
    candidates = single(WRONG_G, GAPS, EVIDENCE)
    assert calls == [] and len(candidates) == 1


def test_picks_true_law_consistent_first():
    calls = []
    source = discriminating_proposer(make_env(TRUE_G, calls), candidate_source=_quadratic_dispatch)
    trace = _run_under_binding(source)
    assert calls == [{"r": 3}]
    assert trace.status == "rolled_back"
    assert trace.applied_graph.node("m").body.to_dict() == TRUE_BODY
    assert trace.candidates[0].candidate_id == "affine_fit"
    assert len(trace.candidates) == 3
    passed = [r for r in trace.validations if r.passed]
    # 四关不可分：quad 插值与真律仿射均过四关；机制保证 first-passed 是与干预一致的真律
    assert len(passed) == 2
    assert passed[0].candidate.candidate_id == "affine_fit"
    assert trace.event_log.events[0].payload["gaps"][0]["target"] == "m"


def test_none_consistent_keeps_order():
    def env_off(point):
        return {"m": 999999, "r": 3, "y": 999999}

    source = discriminating_proposer(env_off, candidate_source=_quadratic_dispatch)
    base = _quadratic_dispatch(WRONG_G, GAPS, EVIDENCE)
    out = source(WRONG_G, GAPS, EVIDENCE)
    assert [c.candidate_id for c in out] == [c.candidate_id for c in base]


def test_first_disagreement_point_used_and_consistent_first():
    from causal_rsi.ir.expr import expr_from_dict

    from causal_rsi.modify.propose import CandidatePatch

    def rival_source(graph, gaps_, evidence_):
        # 故意先 cand_b 后 cand_a：一致优先重排必须产生可观测的顺序翻转
        return (
            CandidatePatch("cand_b", "m", expr_from_dict(op("add", op("mul", var("r"), lit(2)), lit(2)))),
            CandidatePatch("cand_a", "m", expr_from_dict(op("add", op("mul", var("r"), lit(1)), lit(2)))),
        )

    calls = []

    def env5(point):
        calls.append(dict(point))
        return {"m": 5, "r": 3, "y": 8}  # 恰与 cand_a (r+2@3=5) 一致

    source = discriminating_proposer(env5, candidate_source=rival_source)
    out = source(WRONG_G, GAPS, EVIDENCE)
    assert calls == [{"r": 3}]
    assert [c.candidate_id for c in out] == ["cand_a", "cand_b"]  # 翻转自 [cand_b, cand_a]

    calls6 = []

    def env6(point):
        calls6.append(dict(point))
        return {"m": 5.0, "r": 3, "y": 8.0}  # int/float 数值相等语义

    out6 = discriminating_proposer(env6, candidate_source=rival_source)(WRONG_G, GAPS, EVIDENCE)
    assert [c.candidate_id for c in out6] == ["cand_a", "cand_b"]


def test_replay_byte_equal_and_no_new_env():
    ledger = {}

    def memo_env(point):
        key = tuple(sorted(point.items()))
        if key in ledger:
            return ledger[key]
        from causal_rsi.reason.intervene import intervene
        values = intervene(TRUE_G, point).values
        ledger[key] = values
        return values

    source = discriminating_proposer(memo_env, candidate_source=_quadratic_dispatch)
    bind_quadratic_propose(True)
    loop_mod._propose_fn = source
    replay_mod._propose_fn = source
    try:
        trace = self_modify_once(WRONG_G, EVIDENCE, PROBES, enabled=True,
                                 rollback_after_apply=True, validation_config=CONFIG)
        assert len(ledger) == 1
        replayed = replay_modification(trace, WRONG_G, EVIDENCE, PROBES, validation_config=CONFIG)
        assert len(ledger) == 1
    finally:
        bind_quadratic_propose(False)
        loop_mod._propose_fn = propose
        replay_mod._propose_fn = propose
    assert replayed.to_json() == trace.to_json()


def test_type_rejections():
    with pytest.raises(TypeError):
        discriminating_proposer(None)
    with pytest.raises(TypeError):
        discriminating_proposer(lambda p: {"m": 1, "r": 3}, points="xy")
    with pytest.raises(TypeError):
        discriminating_proposer(lambda p: {"m": 1, "r": 3}, points=(True,))


def test_default_source_is_propose_on_v6_graph():
    sc_true = CausalIR.from_dict({"nodes": [
        node("r", [], lit(0)),
        node("m", ["r"], op("add", op("mul", var("r"), lit(2)), lit(1))),
        node("y", ["m"], op("add", var("m"), lit(3)))]})
    sc_wrong = CausalIR.from_dict({"nodes": [
        node("r", [], lit(0)),
        node("m", ["r"], op("add", var("r"), lit(1))),
        node("y", ["m"], op("add", var("m"), lit(3)))]})
    sc_h = Evidence("sh", "history", {"r": 0}, {"m": 1, "r": 0, "y": 4})
    sc_c = Evidence("sc", "counterexample", {"r": -2}, {"m": -3, "r": -2, "y": 0})
    sc_gaps = detect(sc_wrong, (sc_h, sc_c))
    calls = []
    out = discriminating_proposer(make_env(sc_true, calls))(sc_wrong, sc_gaps, (sc_h, sc_c))
    assert calls == [{"r": 3}]
    assert [c.candidate_id for c in out] == ["affine_fit", "counterexample_offset"]


def test_default_points_and_binding_restore():
    assert DEFAULT_DISCRIMINATION_POINTS == (3, 4)
    calls = []
    source = discriminating_proposer(make_env(TRUE_G, calls), candidate_source=_quadratic_dispatch)
    _run_under_binding(source)
    assert loop_mod._propose_fn is propose
    assert replay_mod._propose_fn is propose
