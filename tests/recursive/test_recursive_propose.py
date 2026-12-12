"""docs/0011 的受限 IR proposer、第一层执行绑定与独立 replay。纲领坐标：Q2/L2。"""

import pytest

from causal_rsi.audit import EventLog
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    Evidence,
    ModificationTrace,
    ValidationConfig,
    detect,
    propose,
    replay_modification,
    self_modify_once,
    validate,
    variable_projection,
)
from causal_rsi.modify.apply import apply_candidate
from causal_rsi.modify.patch import materialize_candidate
from causal_rsi.reason import predict
from causal_rsi.recursive import (
    install_executable_propose_interface,
    install_readonly_recursive_interface,
)

OLD_ORDER = "counterexample_offset,affine_fit"
NEW_ORDER = "affine_fit,counterexample_offset"
OLD_IDS = ["counterexample_offset", "affine_fit"]
NEW_IDS = ["affine_fit", "counterexample_offset"]


def variable(nid, body, inputs=(), meta=None):
    return Node(nid, "variable", inputs, body, {} if meta is None else meta)


def base_graph():
    return CausalIR([
        variable("x", Lit(0)),
        variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
        variable("z", Op("mul", (Var("y"), Lit(2))), ("y",)),
    ])


def graph(order=OLD_ORDER):
    return install_executable_propose_interface(base_graph(), order=order)


def readonly_graph():
    return install_readonly_recursive_interface(base_graph())


def evidence():
    return (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def probes():
    return {"p_minus": {"x": -1}, "p_plus": {"x": 3}}


def candidates(current):
    return propose(current, detect(current, evidence()), evidence())


def nonhash_fingerprint(current):
    result = []
    for candidate in candidates(current):
        report = validate(current, candidate, evidence(), probes())
        gates = []
        for gate in report.gates:
            detail = gate.detail
            if gate.name == "consistency":
                detail = {}
            if gate.name == "invariants":
                detail = {k: v for k, v in detail.items() if not k.endswith("_hash")}
            gates.append({
                "name": gate.name,
                "passed": gate.passed,
                "reason": gate.reason,
                "detail": detail,
            })
        result.append({"candidate": candidate.to_dict(), "gates": gates})
    return result


def replace_node(current, target, *, body=None, meta=None):
    old = current.node(target)
    replacement = Node(
        old.nid,
        old.kind,
        old.inputs,
        old.body if body is None else body,
        old.meta if meta is None else meta,
    )
    return CausalIR(replacement if n.nid == target else n for n in current.nodes)


def recursive_run(current, *, rollback=False, enabled=True, rule_flag=True):
    return self_modify_once(
        current,
        evidence(),
        probes(),
        enabled=enabled,
        rollback_after_apply=rollback,
        allow_rule_modification=rule_flag,
        validation_config=ValidationConfig(),
    )


def independent_replay(trace, trusted):
    return replay_modification(
        trace,
        trusted,
        evidence(),
        probes(),
        enabled=True,
        rollback_after_apply=trace.rollback_after_apply,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash,
    )


def rehashed_trace(trace, mutate):
    forged = trace.to_dict()
    mutate(forged)
    log = EventLog()
    for event in forged["event_log"]["events"]:
        log.append(event["kind"], event["payload"])
    forged["event_log"] = log.to_dict()
    return ModificationTrace.from_dict(forged, expected_head_hash=log.head_hash)


def test_direct_ir_body_intervention_rejects_hash_switch_and_semantic_noop():
    before = graph()
    after = graph(NEW_ORDER)
    after_validate = replace_node(after, "validate", body=Lit("diagnostic-no-binding"))
    after_meta = replace_node(after, "x", meta={"diagnostic": "semantic-noop"})
    before_validate = replace_node(before, "validate", body=Lit("diagnostic-no-binding"))
    before_meta = replace_node(before, "x", meta={"diagnostic": "semantic-noop"})

    assert [c.candidate_id for c in candidates(before)] == OLD_IDS
    assert [c.candidate_id for c in candidates(after)] == NEW_IDS
    for changed in (after_validate, after_meta):
        assert changed.content_hash() != after.content_hash()
        assert [c.candidate_id for c in candidates(changed)] == NEW_IDS
        assert nonhash_fingerprint(changed) == nonhash_fingerprint(after)
    for changed in (before_validate, before_meta):
        assert changed.content_hash() != before.content_hash()
        assert [c.candidate_id for c in candidates(changed)] == OLD_IDS
        assert nonhash_fingerprint(changed) == nonhash_fingerprint(before)

    assert {c.to_json() for c in candidates(before)} == {c.to_json() for c in candidates(after)}
    before_by_id = {c.candidate_id: c for c in candidates(before)}
    after_by_id = {c.candidate_id: c for c in candidates(after)}
    assert before_by_id == after_by_id
    assert nonhash_fingerprint(before) == list(reversed(nonhash_fingerprint(after)))


@pytest.mark.parametrize("illegal", ["unknown,affine_fit", "affine_fit,affine_fit", "", "affine_fit"])
def test_executable_interface_rejects_illegal_template_instead_of_fallback(illegal):
    changed = replace_node(graph(), "propose", body=Lit(illegal))
    with pytest.raises(ValueError, match="模板"):
        candidates(changed)


def test_r0_applies_only_rule_once_and_strict_v2_replays_independently():
    original = graph()
    trace = recursive_run(original)

    assert trace.status == "applied"
    assert trace.allow_rule_modification is True
    assert trace.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
    assert [c.candidate_id for c in trace.candidates] == [
        *OLD_IDS, "prefer_first_valid_affine_fit"
    ]
    assert [r.passed for r in trace.validations] == [False, True, True]
    assert trace.candidates[-1].target == "propose"
    assert trace.candidates[-1].body == Lit(NEW_ORDER)
    assert [kind for kind, _ in trace.event_log.replay()] == [
        "detect", "propose", "validate", "validate", "propose_rule", "validate", "apply"
    ]
    assert trace.applied_graph == trace.final_graph
    assert trace.applied_graph.diff(original)["changed"][0]["nid"] == "propose"
    assert trace.applied_graph.node("propose").body == Lit(NEW_ORDER)
    assert trace.applied_graph.node("y") == original.node("y")
    assert original.node("propose").body == Lit(OLD_ORDER)
    assert len([e for e in trace.event_log.events if e.kind == "apply"]) == 1

    second = recursive_run(graph())
    assert second.to_json() == trace.to_json()
    assert second.event_log.head_hash == trace.event_log.head_hash
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )
    assert independent_replay(restored, graph()).to_json() == trace.to_json()


def test_r1_uses_independent_a_then_changes_behavior_and_reaches_no_gap():
    r0 = recursive_run(graph())
    trusted_a = CausalIR.from_json(graph(NEW_ORDER).to_json())
    assert trusted_a.content_hash() == r0.final_graph.content_hash()
    assert trusted_a.to_json() == r0.final_graph.to_json()

    r1 = recursive_run(trusted_a)
    assert r1.status == "applied"
    assert [c.candidate_id for c in r1.candidates] == NEW_IDS
    assert [r.passed for r in r1.validations] == [True, False]
    assert all(c.target != "propose" for c in r1.candidates)
    assert [kind for kind, _ in r1.event_log.replay()] == [
        "detect", "propose", "validate", "validate", "apply"
    ]
    assert r1.final_graph.diff(trusted_a)["changed"][0]["nid"] == "y"
    assert r1.final_graph.node("propose").body == Lit(NEW_ORDER)
    assert predict(variable_projection(r1.final_graph), {"x": 3}).values == {"x": 3, "y": 7, "z": 14}
    assert len([e for e in r1.event_log.events if e.kind == "apply"]) == 1
    assert independent_replay(
        ModificationTrace.from_json(r1.to_json(), expected_head_hash=r1.event_log.head_hash),
        graph(NEW_ORDER),
    ).to_json() == r1.to_json()
    r1_second = recursive_run(graph(NEW_ORDER))
    assert r1_second.to_json() == r1.to_json()
    assert r1_second.event_log.head_hash == r1.event_log.head_hash

    terminal_input = CausalIR.from_json(r1.final_graph.to_json())
    terminal = recursive_run(terminal_input)
    assert terminal.status == "no_gap"
    assert terminal.candidates == () and terminal.applied_graph is None
    assert terminal.final_graph == terminal_input
    assert [kind for kind, _ in terminal.event_log.replay()] == ["detect", "no_gap"]


def test_rollback_restores_rule_hash_json_and_old_behavior_and_replays():
    original = graph()
    trace = recursive_run(original, rollback=True)

    assert trace.status == "rolled_back"
    assert trace.applied_graph.node("propose").body == Lit(NEW_ORDER)
    assert trace.final_graph == original
    assert trace.final_graph.to_json() == original.to_json()
    assert trace.final_graph.content_hash() == original.content_hash()
    assert trace.event_log.events[-1].kind == "rollback"
    assert [c.candidate_id for c in candidates(trace.final_graph)] == OLD_IDS
    assert independent_replay(
        ModificationTrace.from_json(trace.to_json(), expected_head_hash=trace.event_log.head_hash),
        graph(),
    ).to_json() == trace.to_json()
    second = recursive_run(graph(), rollback=True)
    assert second.to_json() == trace.to_json()
    assert second.event_log.head_hash == trace.event_log.head_hash


def test_reverse_legal_patch_is_rejected_by_improvement_gate_and_apply():
    current = graph(NEW_ORDER)
    reverse = CandidatePatch("reverse_regression", "propose", Lit(OLD_ORDER))
    report = validate(current, reverse, evidence(), probes())

    assert report.gates[0].passed
    assert not report.gates[1].passed
    assert report.gates[1].reason == "first_valid_candidate_regressed"
    assert report.gates[1].detail["before_first_valid"] == 0
    assert report.gates[1].detail["after_first_valid"] == 1
    assert report.gates[2].passed
    assert report.gates[3].passed
    assert not report.passed
    with pytest.raises(ValueError, match="重算四关未全过"):
        apply_candidate(current, report, evidence(), probes())


@pytest.mark.parametrize("target,body", [
    ("propose", Lit(OLD_ORDER)),
    ("propose", Lit("unknown,affine_fit")),
    ("validate", Lit(NEW_ORDER)),
])
def test_noop_illegal_and_other_rule_candidates_are_rejected(target, body):
    report = validate(graph(), CandidatePatch("bad_rule", target, body), evidence(), probes())
    assert not report.passed
    with pytest.raises(ValueError):
        apply_candidate(graph(), report, evidence(), probes())


def test_old_readonly_rules_never_gain_apply_permission_from_rule_flag():
    original = readonly_graph()
    trace = recursive_run(original)
    assert trace.status == "applied"
    assert trace.final_graph.diff(original)["changed"][0]["nid"] == "y"
    assert all(c.target == "y" for c in trace.candidates)
    for target in ("propose", "validate"):
        report = validate(original, CandidatePatch("forbidden", target, Lit(NEW_ORDER)), evidence(), probes())
        assert not report.passed
        assert report.gates[3].reason == "rule_target_forbidden"


def test_default_disabled_and_rule_flag_false_preserve_closed_boundaries_and_v1():
    original = graph()
    disabled = recursive_run(original, enabled=False)
    assert disabled.status == "disabled"
    assert disabled.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
    assert disabled.final_graph == original
    assert [e.kind for e in disabled.event_log.events] == ["self_modify_disabled"]

    variable_only = recursive_run(original, rule_flag=False)
    assert variable_only.allow_rule_modification is False
    assert variable_only.to_dict()["schema"] == "causal-rsi-modification-trace-v1"
    assert "allow_rule_modification" not in variable_only.to_dict()
    assert variable_only.final_graph.diff(original)["changed"][0]["nid"] == "y"
    with pytest.raises(ValueError, match="rule flag"):
        replay_modification(
            variable_only,
            original,
            evidence(),
            probes(),
            enabled=True,
            allow_rule_modification=True,
            expected_head_hash=variable_only.event_log.head_hash,
        )


def test_v2_state_invariants_require_apply_and_rollback_events():
    r0 = recursive_run(graph())
    with pytest.raises(ValueError, match="v2.*apply"):
        rehashed_trace(r0, lambda forged: forged["event_log"]["events"].pop(-1))

    rolled = recursive_run(graph(), rollback=True)
    with pytest.raises(ValueError, match="v2.*rollback"):
        rehashed_trace(rolled, lambda forged: forged["event_log"]["events"].pop(-1))


def test_rehashed_rule_report_and_apply_tamper_fail_independent_semantic_replay():
    trace = recursive_run(graph())

    def change_report(forged):
        forged["event_log"]["events"][5]["payload"]["report"]["gates"][1]["detail"]["before_first_valid"] = 99

    forged_report = rehashed_trace(trace, change_report)
    with pytest.raises(ValueError, match="重放漂移"):
        independent_replay(forged_report, graph())
    with pytest.raises(ValueError, match="日志头哈希不符"):
        replay_modification(
            forged_report,
            graph(),
            evidence(),
            probes(),
            enabled=True,
            allow_rule_modification=True,
            validation_config=ValidationConfig(),
            expected_head_hash=trace.event_log.head_hash,
        )

    def change_apply(forged):
        forged["event_log"]["events"][6]["payload"]["after_hash"] = "0" * 64

    with pytest.raises(ValueError, match="v2 apply 图哈希承诺不符"):
        rehashed_trace(trace, change_apply)


def test_truncation_and_rule_flag_mismatch_are_rejected_by_trusted_replay():
    trace = recursive_run(graph())
    forged = trace.to_dict()
    forged["event_log"]["events"].pop()
    with pytest.raises(ValueError):
        ModificationTrace.from_dict(forged, expected_head_hash=trace.event_log.head_hash)

    with pytest.raises(ValueError, match="rule flag"):
        replay_modification(
            trace,
            graph(),
            evidence(),
            probes(),
            enabled=True,
            allow_rule_modification=False,
            expected_head_hash=trace.event_log.head_hash,
        )
