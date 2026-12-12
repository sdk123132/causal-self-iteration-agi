"""docs/0008 的 rule 执行绑定与信任根判别。纲领坐标：Q2/L2。"""

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    Evidence,
    detect,
    propose,
    self_modify_once,
    validate,
)
from causal_rsi.modify.apply import apply_candidate
from causal_rsi.modify.patch import materialize_candidate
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


def behavior_fingerprint(current):
    gaps = detect(current, evidence())
    candidates = propose(current, gaps, evidence())
    reports = [validate(current, item, evidence(), probes()) for item in candidates]
    validations = []
    for report in reports:
        gates = []
        for gate in report.gates:
            item = {"name": gate.name, "passed": gate.passed, "reason": gate.reason}
            if gate.name in {"explanatory_power", "falsifiability"}:
                item["detail"] = gate.detail
            if gate.name == "invariants":
                detail = gate.detail
                detail.pop("before_hash")
                detail.pop("after_hash")
                item["detail"] = detail
            gates.append(item)
        validations.append({"candidate_id": report.candidate.candidate_id, "gates": gates})
    return {
        "gaps": [gap.to_dict() for gap in gaps],
        "candidates": [candidate.to_dict() for candidate in candidates],
        "validations": validations,
    }


@pytest.mark.parametrize("target", ["propose", "validate"])
def test_placeholder_change_changes_hash_but_not_execution_fingerprint(target):
    original = graph()
    baseline = behavior_fingerprint(original)
    patch = CandidatePatch(
        "diagnostic_only", target, Lit(f"diagnostic-{target}-placeholder-change")
    )
    changed = materialize_candidate(original, patch)

    assert changed.content_hash() != original.content_hash()
    assert changed.diff(original)["changed"][0]["nid"] == target
    assert changed.node(target).body == Lit(f"diagnostic-{target}-placeholder-change")
    assert behavior_fingerprint(changed) == baseline
    assert behavior_fingerprint(changed) == behavior_fingerprint(changed)
    assert original.node(target).body == Lit("read-only-interface")


def test_variable_positive_control_proves_behavior_discrimination():
    original = graph()
    candidates = propose(original, detect(original, evidence()), evidence())
    affine = candidates[1]
    report = validate(original, affine, evidence(), probes())

    assert report.passed
    falsifiability = report.gates[2].detail
    assert falsifiability["before"]["p_plus"]["y"] == 4
    assert falsifiability["before"]["p_plus"]["z"] == 8
    assert falsifiability["after"]["p_plus"]["y"] == 7
    assert falsifiability["after"]["p_plus"]["z"] == 14


@pytest.mark.parametrize("target", ["propose", "validate"])
def test_real_rule_report_and_apply_still_reject_rule_modification(target):
    original = graph()
    candidate = CandidatePatch("rule_change", target, Lit("forbidden"))
    report = validate(original, candidate, evidence(), probes())

    assert not report.passed
    assert report.gates[3].reason == "rule_target_forbidden"
    with pytest.raises(ValueError, match="重算四关未全过"):
        apply_candidate(original, report, evidence(), probes())


def test_default_closed_remains_unchanged_during_diagnostic():
    original = graph()
    trace = self_modify_once(original, evidence(), probes())

    assert trace.status == "disabled"
    assert trace.final_graph == original
    assert [kind for kind, _ in trace.event_log.replay()] == ["self_modify_disabled"]
