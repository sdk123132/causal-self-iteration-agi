"""docs/0005 的 M1 三终态、apply/rollback 与语义 replay 集成验收。纲领坐标：Q1/L1。"""

import pytest

from causal_rsi.audit import EventLog
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    Evidence,
    GateResult,
    ModificationTrace,
    ValidationConfig,
    ValidationReport,
    replay_modification,
    self_modify_once,
    variable_projection,
)
from causal_rsi.modify.apply import apply_candidate
from causal_rsi.modify.patch import materialize_candidate
from causal_rsi.reason import predict
from causal_rsi.recursive import install_readonly_recursive_interface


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


def positive():
    return self_modify_once(
        graph(), evidence(), probes(), enabled=True, rollback_after_apply=True
    )


def replay_positive(trace):
    return replay_modification(
        trace,
        graph(),
        evidence(),
        probes(),
        enabled=True,
        rollback_after_apply=True,
        validation_config=ValidationConfig(),
    )


def test_default_disabled_has_no_stage_or_mutation_and_replays():
    original = graph()
    trace = self_modify_once(original, evidence(), probes())

    assert trace.status == "disabled"
    assert trace.final_graph == original
    assert trace.applied_graph is None
    assert trace.gaps == () and trace.candidates == () and trace.validations == ()
    assert [kind for kind, _ in trace.event_log.replay()] == ["self_modify_disabled"]
    restored = ModificationTrace.from_json(trace.to_json())
    assert replay_modification(
        restored, graph(), evidence(), probes(), validation_config=ValidationConfig()
    ).to_json() == trace.to_json()


def test_preregistered_positive_apply_rollback_chain_and_exact_values():
    original = graph()
    trace = positive()

    assert trace.status == "rolled_back"
    assert [item.candidate_id for item in trace.candidates] == [
        "counterexample_offset", "affine_fit"
    ]
    assert [report.passed for report in trace.validations] == [False, True]
    assert trace.applied_graph is not None
    assert predict(variable_projection(trace.applied_graph), {"x": 3}).values["y"] == 7
    assert predict(variable_projection(trace.applied_graph), {"x": 3}).values["z"] == 14
    assert trace.final_graph == original
    assert trace.final_graph.to_json() == original.to_json()
    assert trace.final_graph.content_hash() == original.content_hash()
    assert trace.applied_graph.diff(original)["changed"][0]["nid"] == "y"
    assert trace.applied_graph.node("propose") == original.node("propose")
    assert trace.applied_graph.node("validate") == original.node("validate")
    assert [kind for kind, _ in trace.event_log.replay()] == [
        "detect", "propose", "validate", "validate", "apply", "rollback"
    ]
    apply_event = trace.event_log.replay()[4][1]
    assert apply_event["before_hash"] == original.content_hash()
    assert apply_event["after_hash"] == trace.applied_graph.content_hash()


def test_two_independent_constructions_and_json_semantic_replay_have_zero_drift():
    first = positive()
    second = positive()

    assert second.to_json() == first.to_json()
    assert second.event_log.head_hash == first.event_log.head_hash
    restored = ModificationTrace.from_json(
        first.to_json(), expected_head_hash=first.event_log.head_hash
    )
    replayed = replay_positive(restored)
    assert replayed.to_json() == first.to_json()
    assert replayed.event_log.head_hash == first.event_log.head_hash


def test_no_valid_candidate_has_terminal_event_no_apply_and_replays():
    trace = self_modify_once(
        graph(),
        evidence(),
        probes(),
        enabled=True,
        validation_config=ValidationConfig(max_total_ast_nodes=9),
    )

    assert trace.status == "no_valid_candidate"
    assert trace.final_graph == graph()
    assert trace.applied_graph is None
    kinds = [kind for kind, _ in trace.event_log.replay()]
    assert kinds == ["detect", "propose", "validate", "validate", "no_valid_candidate"]
    assert "apply" not in kinds and "rollback" not in kinds
    assert replay_modification(
        ModificationTrace.from_json(trace.to_json()),
        graph(),
        evidence(),
        probes(),
        enabled=True,
        validation_config=ValidationConfig(max_total_ast_nodes=9),
    ).to_json() == trace.to_json()


def test_applied_without_rollback_state_invariants_and_replay():
    trace = self_modify_once(graph(), evidence(), probes(), enabled=True)

    assert trace.status == "applied"
    assert trace.final_graph == trace.applied_graph
    assert trace.final_graph != graph()
    assert [kind for kind, _ in trace.event_log.replay()][-1] == "apply"
    replayed = replay_modification(
        ModificationTrace.from_json(trace.to_json()),
        graph(),
        evidence(),
        probes(),
        enabled=True,
        validation_config=ValidationConfig(),
    )
    assert replayed.to_json() == trace.to_json()


def test_no_gap_state_invariants_and_replay():
    covered = (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 3, "z": 6}),
    )
    trace = self_modify_once(graph(), covered, probes(), enabled=True)

    assert trace.status == "no_gap"
    assert trace.final_graph == graph()
    assert [kind for kind, _ in trace.event_log.replay()] == ["detect", "no_gap"]
    replayed = replay_modification(
        ModificationTrace.from_json(trace.to_json()),
        graph(),
        covered,
        probes(),
        enabled=True,
        validation_config=ValidationConfig(),
    )
    assert replayed.to_json() == trace.to_json()


def test_stale_hash_payload_tamper_is_rejected():
    forged = positive().to_dict()
    forged["event_log"]["events"][0]["payload"]["gaps"][0]["target"] = "z"

    with pytest.raises(ValueError, match="事件哈希不符"):
        ModificationTrace.from_dict(forged)


def test_tail_truncation_is_rejected_by_original_trusted_head():
    trace = positive()
    forged = trace.to_dict()
    forged["event_log"]["events"].pop()

    with pytest.raises(ValueError, match="日志头哈希不符"):
        ModificationTrace.from_dict(
            forged, expected_head_hash=trace.event_log.head_hash
        )


def _rehash_trace_events(forged):
    rehashed = EventLog()
    for event in forged["event_log"]["events"]:
        rehashed.append(event["kind"], event["payload"])
    forged["event_log"] = rehashed.to_dict()
    return rehashed


def test_rehashed_validation_tamper_passes_chain_but_fails_semantic_replay():
    forged = positive().to_dict()
    forged["event_log"]["events"][2]["payload"]["report"]["gates"][1]["passed"] = True
    rehashed = _rehash_trace_events(forged)
    rehashed.verify(expected_head_hash=rehashed.head_hash)

    forged_trace = ModificationTrace.from_dict(
        forged, expected_head_hash=rehashed.head_hash
    )
    with pytest.raises(ValueError, match="重放漂移"):
        replay_positive(forged_trace)


def test_rehashed_apply_hash_tamper_fails_semantic_replay():
    forged = positive().to_dict()
    forged["event_log"]["events"][4]["payload"]["after_hash"] = "0" * 64
    rehashed = _rehash_trace_events(forged)
    forged_trace = ModificationTrace.from_dict(
        forged, expected_head_hash=rehashed.head_hash
    )

    with pytest.raises(ValueError, match="重放漂移"):
        replay_positive(forged_trace)


def test_rehashed_missing_rollback_cannot_be_ignored_by_semantic_replay():
    forged = positive().to_dict()
    forged["event_log"]["events"].pop()
    rehashed = _rehash_trace_events(forged)
    forged_trace = ModificationTrace.from_dict(
        forged, expected_head_hash=rehashed.head_hash
    )

    with pytest.raises(ValueError, match="重放漂移"):
        replay_positive(forged_trace)


def _forged_all_pass_report(candidate):
    original = graph()
    candidate_graph = materialize_candidate(original, candidate)
    return ValidationReport(candidate, (
        GateResult("consistency", True, "ok", {
            "candidate_hash": candidate_graph.content_hash()
        }),
        GateResult("explanatory_power", True, "ok"),
        GateResult("falsifiability", True, "ok"),
        GateResult("invariants", True, "ok", {
            "before_hash": original.content_hash(),
            "after_hash": candidate_graph.content_hash(),
        }),
    ))


def test_adversarial_apply_recomputes_g2_instead_of_trusting_forged_report():
    rejected = positive().validations[0].candidate
    forged = _forged_all_pass_report(rejected)

    with pytest.raises(ValueError, match="重算"):
        apply_candidate(graph(), forged, evidence(), probes())


def test_adversarial_apply_recomputes_rule_invariant():
    rule_candidate = CandidatePatch("rule_change", "propose", Lit("forged-rule"))
    forged = _forged_all_pass_report(rule_candidate)

    with pytest.raises(ValueError, match="重算"):
        apply_candidate(graph(), forged, evidence(), probes())


def test_adversarial_trace_rejects_contradictory_status_without_replay():
    forged = self_modify_once(graph(), evidence(), probes()).to_dict()
    forged["status"] = "applied"

    with pytest.raises(ValueError, match="状态"):
        ModificationTrace.from_dict(forged)


def test_adversarial_replay_uses_independent_trusted_probe_not_embedded_probe():
    forged = self_modify_once(
        graph(),
        evidence(),
        {"p_minus": {"x": -1}, "p_plus": {"x": 4}},
        enabled=True,
        rollback_after_apply=True,
    )

    with pytest.raises(ValueError, match="重放漂移"):
        replay_modification(
            forged,
            graph(),
            evidence(),
            probes(),
            enabled=True,
            rollback_after_apply=True,
            validation_config=ValidationConfig(),
        )
