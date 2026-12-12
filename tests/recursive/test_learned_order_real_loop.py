"""0814/0816：PURE q2 规则 artifact 与真实修改闭环契约。"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

from causal_rsi.ir import CausalIR
from causal_rsi.modify import Evidence, replay_modification, self_modify_once
from causal_rsi.modify import loop as loop_module
from causal_rsi.modify import replay as replay_module
from causal_rsi.modify.learned_order import (
    LearnedOrderError,
    LearnedOrderRule,
    affine_first_proposer,
    bound_learned_order,
    bound_proposer,
    evidence_q_a,
    learned_order_proposer,
)
from causal_rsi.modify.propose import propose
from causal_rsi.modify.validate import ValidationConfig


ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "logs" / "automation" / "m8_learned_order_exact.py"
SPEC = importlib.util.spec_from_file_location("m8_0810_for_0814_tests", DRIVER)
exact = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(exact)


def context(kind="quadratic", a=4, c=-1, hx=1, cx=3, m=1):
    spec = {"task_id": "contract", "family": f"{kind}_{a}", "kind": kind,
            "a": a, "c": c, "hx": hx, "cx": cx, "m": m}
    spec["b"] = exact.base.truth_y(spec, hx)-m*hx
    graph, evidence, probes = exact.base.make_fixture(spec)
    config = ValidationConfig(**exact.base.CONFIG_DICT)
    gaps = exact.base._src()["detect"](graph, evidence)
    return graph, evidence, probes, config, gaps


def test_artifact_is_frozen_and_invalid_data_fails_closed():
    rule = LearnedOrderRule.load()
    assert rule.q_threshold.numerator == 2
    assert rule.q_threshold.denominator == 1
    assert len(rule.digest) == 64
    data = rule.to_dict()
    assert data["rule_id"] == "pure_q2_quadratic_first"
    for key, value in (("q_a_exact", "1/0"), ("source_result_sha256", "0"*64),
                       ("schema", "evil"), ("extra", True)):
        changed = copy.deepcopy(data)
        if key == "extra":
            changed[key] = value
        else:
            changed[key] = value
        with pytest.raises(LearnedOrderError):
            LearnedOrderRule.from_dict(changed)
    with pytest.raises(LearnedOrderError):
        LearnedOrderRule.from_dict({**data, "q_a_exact": "not-a-number"})


def test_default_binding_and_context_restore():
    old_loop, old_replay = loop_module._propose_fn, replay_module._propose_fn
    assert old_loop is propose and old_replay is propose
    rule = LearnedOrderRule.load()
    with bound_learned_order(rule):
        assert loop_module._propose_fn is not propose
        assert replay_module._propose_fn is loop_module._propose_fn
    assert loop_module._propose_fn is old_loop
    assert replay_module._propose_fn is old_replay
    other = affine_first_proposer()
    with bound_proposer(other):
        assert loop_module._propose_fn is other
        assert replay_module._propose_fn is other
    assert loop_module._propose_fn is old_loop
    assert replay_module._propose_fn is old_replay


def test_q_branches_preserve_exact_candidate_bodies():
    rule = LearnedOrderRule.load()
    high = context()
    low = context(kind="affine", a=6, c=-1, hx=2, cx=3)
    high_q = evidence_q_a(high[4], high[1])
    low_q = evidence_q_a(low[4], low[1])
    assert high_q >= 2 and low_q < 2

    for current, expected in ((high, ("quadratic_fit", "counterexample_offset", "affine_fit")),
                             (low, ("counterexample_offset", "affine_fit", "quadratic_fit"))):
        graph, evidence, _, _, gaps = current
        from causal_rsi.modify.learned_order import reduced_quadratic_source
        pool = reduced_quadratic_source(graph, gaps, evidence)
        proposer = learned_order_proposer(rule)
        ordered = proposer(graph, gaps, evidence)
        assert tuple(c.candidate_id for c in ordered) == expected
        assert {c.candidate_id: c.to_dict() for c in ordered} == {
            c.candidate_id: c.to_dict() for c in pool}
        affine = affine_first_proposer()(graph, gaps, evidence)
        assert tuple(c.candidate_id for c in affine) == (
            "counterexample_offset", "affine_fit", "quadratic_fit")


def test_real_apply_rollback_replay_and_wrong_head_rejected():
    rule = LearnedOrderRule.load()
    graph, evidence, probes, config, gaps = context()
    original_json = graph.to_json()
    evidence_data = [item.to_dict() for item in evidence]
    with bound_learned_order(rule):
        trace = self_modify_once(
            graph, evidence, probes, enabled=True,
            rollback_after_apply=True, validation_config=config,
        )
        assert trace.status == "rolled_back"
        assert trace.applied_graph is not None
        assert trace.final_graph.to_json() == original_json
        assert trace.event_log.verify() is True
        kinds = [event.kind for event in trace.event_log.events]
        assert kinds.count("apply") == kinds.count("rollback") == 1
        head = trace.event_log.head_hash
        replayed = replay_modification(
            trace, graph, evidence, probes,
            enabled=True, rollback_after_apply=True,
            validation_config=config, expected_head_hash=head,
        )
        assert replayed.to_json() == trace.to_json()
        with pytest.raises(ValueError, match="日志头哈希不符"):
            replay_modification(
                trace, graph, evidence, probes,
                enabled=True, rollback_after_apply=True,
                validation_config=config, expected_head_hash="0"*64,
            )
        changed_probes = {"p7": {"x": 8}}
        with pytest.raises(ValueError):
            replay_modification(
                trace, graph, evidence, changed_probes,
                enabled=True, rollback_after_apply=True,
                validation_config=config, expected_head_hash=head,
            )
    assert graph.to_json() == original_json
    assert [item.to_dict() for item in evidence] == evidence_data
    restored_graph = CausalIR.from_json(original_json)
    restored_evidence = tuple(Evidence.from_dict(item) for item in evidence_data)
    assert restored_graph.to_json() == original_json
    assert loop_module._propose_fn is propose
    assert replay_module._propose_fn is propose
