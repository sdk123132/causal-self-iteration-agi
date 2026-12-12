"""docs/0019 的 v2 防御失败分支故障注入与状态契约。纲领坐标：Q2/L2。"""

import pytest

import causal_rsi.modify.loop as loop_module
import causal_rsi.modify.replay as replay_module
from causal_rsi.audit import EventLog
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
    variable_projection,
)
from causal_rsi.modify.validate import GateResult, ValidationReport
from causal_rsi.reason import predict
from causal_rsi.recursive import install_executable_propose_interface

OLD_ORDER = "counterexample_offset,affine_fit"
NEW_ORDER = "affine_fit,counterexample_offset"
RULE_ID = "prefer_first_valid_affine_fit"
IDS = ["counterexample_offset", "affine_fit", RULE_ID]
GATE_NAMES = ("consistency", "explanatory_power", "falsifiability", "invariants")


def graph(order=OLD_ORDER):
    base = CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(1))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])
    return install_executable_propose_interface(base, order=order)


def evidence():
    return (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def probes():
    return {"p_minus": {"x": -1}, "p_plus": {"x": 3}}


def run(current):
    return self_modify_once(
        current,
        evidence(),
        probes(),
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
    )


def inject_rule_failure(monkeypatch, module):
    real_validate = module.validate

    def injected(current, candidate, items, checked_probes, config=None):
        report = real_validate(current, candidate, items, checked_probes, config)
        if candidate.candidate_id != RULE_ID:
            return report
        return ValidationReport(candidate, tuple(
            GateResult(name, False, "injected_rule_failure", {"fault": "F1"})
            for name in GATE_NAMES
        ))

    monkeypatch.setattr(module, "validate", injected)


def inject_apply_failure(monkeypatch, module):
    def injected(*args, **kwargs):
        raise ValueError("injected apply failure")

    monkeypatch.setattr(module, "apply_candidate", injected)


def restore(trace):
    return ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )


def replay(trace, trusted):
    return replay_modification(
        restore(trace),
        trusted,
        evidence(),
        probes(),
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash,
    )


def rehashed(trace, mutate):
    forged = trace.to_dict()
    mutate(forged)
    log = EventLog()
    for event in forged["event_log"]["events"]:
        log.append(event["kind"], event["payload"])
    forged["event_log"] = log.to_dict()
    return ModificationTrace.from_dict(forged, expected_head_hash=log.head_hash)


def test_f1_rejected_optional_rule_falls_back_to_variable_and_replays(monkeypatch):
    original = graph()
    before_json = original.to_json()
    inject_rule_failure(monkeypatch, loop_module)

    trace = run(original)
    second = run(graph())
    assert second.to_json() == trace.to_json()
    assert second.event_log.head_hash == trace.event_log.head_hash
    assert trace.status == "applied"
    assert [candidate.candidate_id for candidate in trace.candidates] == IDS
    assert [report.passed for report in trace.validations] == [False, True, False]
    assert [event.kind for event in trace.event_log.events] == [
        "detect", "propose", "validate", "validate", "propose_rule", "validate", "apply"
    ]
    apply_events = [event for event in trace.event_log.events if event.kind == "apply"]
    assert len(apply_events) == 1
    assert apply_events[0].payload["candidate"]["target"] == "y"
    assert trace.applied_graph == trace.final_graph
    changed = original.diff(trace.final_graph)["changed"]
    assert [item["nid"] for item in changed] == ["y"]
    assert trace.final_graph.node("propose").body == Lit(OLD_ORDER)
    assert predict(variable_projection(trace.final_graph), {"x": 3}).values == {
        "x": 3, "y": 7, "z": 14
    }
    assert original.to_json() == before_json

    inject_rule_failure(monkeypatch, replay_module)
    assert replay(trace, graph()).to_json() == trace.to_json()


def test_f2_apply_failure_is_exact_zero_apply_rollback_and_replays(monkeypatch):
    original = graph()
    before_json = original.to_json()
    before_hash = original.content_hash()
    inject_apply_failure(monkeypatch, loop_module)

    trace = run(original)
    second = run(graph())
    assert second.to_json() == trace.to_json()
    assert second.event_log.head_hash == trace.event_log.head_hash
    assert trace.status == "rolled_back"
    assert trace.applied_graph is None
    assert trace.final_graph == original
    assert trace.final_graph.to_json() == before_json
    assert trace.final_graph.content_hash() == before_hash
    assert [candidate.candidate_id for candidate in trace.candidates] == IDS
    assert [report.passed for report in trace.validations] == [False, True, True]
    assert [event.kind for event in trace.event_log.events] == [
        "detect", "propose", "validate", "validate", "propose_rule", "validate", "rollback"
    ]
    assert not [event for event in trace.event_log.events if event.kind == "apply"]
    rollback = trace.event_log.events[-1].payload
    assert rollback["reason"] == "apply_failed"
    assert rollback["from_hash"] == rollback["to_hash"] == before_hash
    assert rollback["error"] == "injected apply failure"
    assert original.to_json() == before_json

    inject_apply_failure(monkeypatch, replay_module)
    assert replay(trace, graph()).to_json() == trace.to_json()

    def drop_rollback(forged):
        forged["event_log"]["events"].pop()

    def add_apply(forged):
        forged["event_log"]["events"].append({
            "kind": "apply",
            "payload": {
                "before_hash": before_hash,
                "after_hash": before_hash,
                "candidate": trace.candidates[-1].to_dict(),
            },
        })

    def change_final(forged):
        forged["final_graph"] = graph(NEW_ORDER).to_dict()

    def add_applied_graph(forged):
        forged["applied_graph"] = graph(NEW_ORDER).to_dict()

    for mutation in (drop_rollback, add_apply, change_final, add_applied_graph):
        with pytest.raises(ValueError):
            rehashed(trace, mutation)


def test_f3_rule_rejection_then_variable_apply_failure_replays(monkeypatch):
    original = graph()
    before_json = original.to_json()
    before_hash = original.content_hash()
    inject_rule_failure(monkeypatch, loop_module)
    inject_apply_failure(monkeypatch, loop_module)

    trace = run(original)
    second = run(graph())
    assert second.to_json() == trace.to_json()
    assert second.event_log.head_hash == trace.event_log.head_hash
    assert trace.status == "rolled_back"
    assert trace.applied_graph is None
    assert trace.final_graph == original
    assert [candidate.candidate_id for candidate in trace.candidates] == IDS
    assert [report.passed for report in trace.validations] == [False, True, False]
    assert [event.kind for event in trace.event_log.events] == [
        "detect", "propose", "validate", "validate", "propose_rule", "validate", "rollback"
    ]
    assert not [event for event in trace.event_log.events if event.kind == "apply"]
    rollback = trace.event_log.events[-1].payload
    assert rollback["reason"] == "apply_failed"
    assert rollback["from_hash"] == rollback["to_hash"] == before_hash
    assert rollback["error"] == "injected apply failure"
    assert trace.final_graph.node("propose").body == Lit(OLD_ORDER)
    assert original.to_json() == before_json

    inject_rule_failure(monkeypatch, replay_module)
    inject_apply_failure(monkeypatch, replay_module)
    assert replay(trace, graph()).to_json() == trace.to_json()

    def forge_rule_passed(forged):
        for gate in forged["validations"][2]["gates"]:
            gate["passed"] = True

    forged = rehashed(trace, forge_rule_passed)
    with pytest.raises(ValueError, match="重放漂移"):
        replay(forged, graph())


def test_f4_variable_apply_failure_without_rule_attempt_replays(monkeypatch):
    original = graph(NEW_ORDER)
    before_json = original.to_json()
    before_hash = original.content_hash()
    inject_apply_failure(monkeypatch, loop_module)

    trace = run(original)
    second = run(graph(NEW_ORDER))
    assert second.to_json() == trace.to_json()
    assert second.event_log.head_hash == trace.event_log.head_hash
    assert trace.status == "rolled_back"
    assert trace.applied_graph is None
    assert trace.final_graph == original
    assert [candidate.candidate_id for candidate in trace.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    assert [report.passed for report in trace.validations] == [True, False]
    assert all(candidate.target != "propose" for candidate in trace.candidates)
    assert [event.kind for event in trace.event_log.events] == [
        "detect", "propose", "validate", "validate", "rollback"
    ]
    assert not [event for event in trace.event_log.events if event.kind == "apply"]
    rollback = trace.event_log.events[-1].payload
    assert rollback["reason"] == "apply_failed"
    assert rollback["from_hash"] == rollback["to_hash"] == before_hash
    assert rollback["error"] == "injected apply failure"
    assert trace.final_graph.node("propose").body == Lit(NEW_ORDER)
    assert original.to_json() == before_json

    inject_apply_failure(monkeypatch, replay_module)
    assert replay(trace, graph(NEW_ORDER)).to_json() == trace.to_json()

    def drop_rollback(forged):
        forged["event_log"]["events"].pop()

    def add_rule_event(forged):
        forged["event_log"]["events"].insert(-1, {
            "kind": "propose_rule",
            "payload": {
                "original_hash": before_hash,
                "candidate": {
                    "candidate_id": RULE_ID,
                    "target": "propose",
                    "body": {"type": "lit", "value": OLD_ORDER},
                },
            },
        })

    def add_apply(forged):
        forged["event_log"]["events"].append({
            "kind": "apply",
            "payload": {
                "before_hash": before_hash,
                "after_hash": before_hash,
                "candidate": trace.candidates[0].to_dict(),
            },
        })

    for mutation in (drop_rollback, add_rule_event, add_apply):
        with pytest.raises(ValueError):
            rehashed(trace, mutation)
