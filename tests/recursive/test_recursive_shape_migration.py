"""docs/0025 的非 x+数值截距原目标形状最小迁移判别。纲领坐标：Q2/L2。"""

import pytest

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
from causal_rsi.recursive import install_executable_propose_interface

OLD = "counterexample_offset,affine_fit"
NEW = "affine_fit,counterexample_offset"
OLD_REJECTION = "M1 最小 propose 目标必须为 x + 数值截距"
NEW_REJECTION = "M1 最小 propose 目标必须为 x + 数值截距或 x * 数值系数"
OFFSET_BODY = Op("add", (Var("x"), Lit(3)))
AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))


def variable_graph(body=None):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node(
            "y",
            "variable",
            ("x",),
            Op("mul", (Var("x"), Lit(3))) if body is None else body,
            {},
        ),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def graph(order=OLD, *, multiplicative=True, body=None):
    return install_executable_propose_interface(
        variable_graph(body),
        order=order,
        allow_multiplicative_target=multiplicative,
    )


def evidence():
    return (
        Evidence("h4", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c4", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def probes():
    return {"p4": {"x": 3}}


def candidates(current):
    return propose(current, detect(current, evidence()), evidence())


def behavior(current):
    result = []
    for candidate in candidates(current):
        report = validate(current, candidate, evidence(), probes(), ValidationConfig())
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
    return CausalIR(replacement if node.nid == target else node for node in current.nodes)


def run(current, *, rule_flag=True):
    return self_modify_once(
        current,
        evidence(),
        probes(),
        enabled=True,
        allow_rule_modification=rule_flag,
        validation_config=ValidationConfig(),
    )


def replay(trace, trusted):
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )
    return replay_modification(
        restored,
        trusted,
        evidence(),
        probes(),
        enabled=True,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash,
    )


def test_external_templates_extend_only_opt_in_multiplicative_shape():
    old = graph()
    new = graph(NEW)
    assert old.node("propose").meta == new.node("propose").meta == {
        "interface": "propose",
        "read_only": False,
        "semantics": "ordered_template_v2",
        "version": 3,
    }
    for current, expected_ids, expected_pass in (
        (old, ["counterexample_offset", "affine_fit"], [False, True]),
        (new, ["affine_fit", "counterexample_offset"], [True, False]),
    ):
        before_json = current.to_json()
        before_hash = current.content_hash()
        gaps = detect(current, evidence())
        assert len(gaps) == 1
        assert gaps[0].evidence_id == "c4" and gaps[0].target == "y"
        assert gaps[0].actual == {"y": 6, "z": 12}
        assert gaps[0].expected == {"y": 5, "z": 10}
        items = candidates(current)
        assert [item.candidate_id for item in items] == expected_ids
        by_id = {item.candidate_id: item for item in items}
        assert by_id["counterexample_offset"].body == OFFSET_BODY
        assert by_id["affine_fit"].body == AFFINE_BODY
        reports = [validate(current, item, evidence(), probes(), ValidationConfig()) for item in items]
        assert [report.passed for report in reports] == expected_pass
        offset_report = reports[expected_ids.index("counterexample_offset")]
        assert offset_report.gates[1].reason == "history_coverage_regressed"
        affine_graph = materialize_candidate(current, by_id["affine_fit"])
        assert predict(variable_projection(affine_graph), probes()["p4"]).values == {
            "x": 3, "y": 7, "z": 14
        }
        assert current.to_json() == before_json
        assert current.content_hash() == before_hash

    assert {item.to_json() for item in candidates(old)} == {
        item.to_json() for item in candidates(new)
    }
    for changed in (
        replace_node(new, "validate", body=Lit("diagnostic-no-binding")),
        replace_node(new, "x", meta={"diagnostic": "semantic-noop"}),
    ):
        assert changed.content_hash() != new.content_hash()
        assert behavior(changed) == behavior(new)

    legacy_graphs = (
        install_executable_propose_interface(variable_graph(), order=OLD),
        graph(multiplicative=False),
    )
    for legacy in legacy_graphs:
        assert legacy.node("propose").meta == {
            "interface": "propose",
            "read_only": False,
            "semantics": "ordered_template_v1",
            "version": 2,
        }
        with pytest.raises(ValueError) as caught:
            candidates(legacy)
        assert str(caught.value) == OLD_REJECTION

    unsupported = graph(body=Op("mul", (Var("x"), Var("x"))))
    before_json = unsupported.to_json()
    before_hash = unsupported.content_hash()
    with pytest.raises(ValueError) as caught:
        propose(unsupported, detect(new, evidence()), evidence())
    assert str(caught.value) == NEW_REJECTION
    assert unsupported.to_json() == before_json
    assert unsupported.content_hash() == before_hash

    malformed_meta = dict(new.node("propose").meta)
    del malformed_meta["read_only"]
    malformed = replace_node(new, "propose", meta=malformed_meta)
    with pytest.raises(ValueError):
        candidates(malformed)


def test_rule_binding_migrates_on_n4_with_replay_and_zero_drift():
    original = graph()
    original_json = original.to_json()
    original_hash = original.content_hash()
    r0 = run(original)
    assert r0.status == "applied"
    assert r0.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
    assert [item.candidate_id for item in r0.candidates] == [
        "counterexample_offset", "affine_fit", "prefer_first_valid_affine_fit"
    ]
    assert [report.passed for report in r0.validations] == [False, True, True]
    assert [event.kind for event in r0.event_log.events] == [
        "detect", "propose", "validate", "validate", "propose_rule", "validate", "apply"
    ]
    assert sum(event.kind == "apply" for event in r0.event_log.events) == 1
    diff = r0.final_graph.diff(original)
    assert not diff["added"] and not diff["removed"]
    assert [item["nid"] for item in diff["changed"]] == ["propose"]
    assert r0.final_graph.node("propose").body == Lit(NEW)
    assert r0.final_graph.node("y") == original.node("y")
    assert original.node("propose").body == Lit(OLD)
    assert original.to_json() == original_json
    assert original.content_hash() == original_hash
    r0_second = run(graph())
    assert r0_second.to_json() == r0.to_json()
    assert r0_second.event_log.head_hash == r0.event_log.head_hash
    assert replay(r0, graph()).to_json() == r0.to_json()

    trusted_a = CausalIR.from_json(graph(NEW).to_json())
    trusted_a_json = trusted_a.to_json()
    trusted_a_hash = trusted_a.content_hash()
    assert trusted_a.to_json() == r0.final_graph.to_json()
    assert trusted_a.content_hash() == r0.final_graph.content_hash()
    r1 = run(trusted_a)
    assert r1.status == "applied"
    assert r1.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
    assert [item.candidate_id for item in r1.candidates] == ["affine_fit", "counterexample_offset"]
    assert [report.passed for report in r1.validations] == [True, False]
    assert all(item.target != "propose" for item in r1.candidates)
    assert [event.kind for event in r1.event_log.events] == [
        "detect", "propose", "validate", "validate", "apply"
    ]
    assert sum(event.kind == "apply" for event in r1.event_log.events) == 1
    diff = r1.final_graph.diff(trusted_a)
    assert not diff["added"] and not diff["removed"]
    assert [item["nid"] for item in diff["changed"]] == ["y"]
    assert r1.final_graph.node("y").body == AFFINE_BODY
    assert trusted_a.to_json() == trusted_a_json
    assert trusted_a.content_hash() == trusted_a_hash
    assert predict(variable_projection(r1.final_graph), probes()["p4"]).values == {
        "x": 3, "y": 7, "z": 14
    }
    r1_second = run(graph(NEW))
    assert r1_second.to_json() == r1.to_json()
    assert r1_second.event_log.head_hash == r1.event_log.head_hash
    assert replay(r1, graph(NEW)).to_json() == r1.to_json()

    terminal = run(CausalIR.from_json(r1.final_graph.to_json()))
    assert terminal.status == "no_gap"
    assert terminal.candidates == () and terminal.applied_graph is None
    assert sum(event.kind == "apply" for event in terminal.event_log.events) == 0


def test_direct_variable_control_and_reverse_rule_regression_on_n4():
    direct = run(graph(), rule_flag=False)
    r1 = run(graph(NEW))
    assert direct.status == r1.status == "applied"
    assert direct.to_dict()["schema"] == "causal-rsi-modification-trace-v1"
    assert [item.candidate_id for item in direct.candidates] == [
        "counterexample_offset", "affine_fit"
    ]
    assert [report.passed for report in direct.validations] == [False, True]
    assert direct.final_graph.node("y").body == AFFINE_BODY
    assert predict(variable_projection(direct.final_graph), probes()["p4"]).values == {
        "x": 3, "y": 7, "z": 14
    }
    direct_variables = variable_projection(direct.final_graph)
    recursive_variables = variable_projection(r1.final_graph)
    assert direct_variables.to_json() == recursive_variables.to_json()
    assert direct_variables.content_hash() == recursive_variables.content_hash()
    diff = direct.final_graph.diff(r1.final_graph)
    assert not diff["added"] and not diff["removed"]
    assert [item["nid"] for item in diff["changed"]] == ["propose"]
    assert direct.final_graph.node("propose").body == Lit(OLD)
    assert r1.final_graph.node("propose").body == Lit(NEW)

    current = graph(NEW)
    reverse = CandidatePatch("reverse_regression", "propose", Lit(OLD))
    report = validate(current, reverse, evidence(), probes(), ValidationConfig())
    assert [gate.passed for gate in report.gates] == [True, False, True, True]
    assert report.gates[1].reason == "first_valid_candidate_regressed"
    assert report.gates[1].detail["before_first_valid"] == 0
    assert report.gates[1].detail["after_first_valid"] == 1
    with pytest.raises(ValueError, match="重算四关未全过"):
        apply_candidate(current, report, evidence(), probes(), ValidationConfig())
