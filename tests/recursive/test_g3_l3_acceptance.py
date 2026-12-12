"""M7-4a v2 G3/L3 统一验收。纲领坐标：Q1/Q2/Q7/L3。"""

import hashlib
from pathlib import Path

import pytest

from causal_rsi.audit import EventLog
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    Evidence,
    ModificationTrace,
    replay_modification,
    self_modify_once,
    validate,
)
from causal_rsi.modify import loop as loop_module
from causal_rsi.modify.apply import apply_candidate
from causal_rsi.recursive import install_executable_propose_interface


ROOT = Path(__file__).resolve().parents[2]
OLD_ORDER = "counterexample_offset,affine_fit"
NEW_ORDER = "affine_fit,counterexample_offset"
BASELINE_COMMIT = "ebc62bbcb7c2f59f51e17ca9fbaee5692bf80e85"
EXPECTED_HEADS = {
    "r0": "eb3be3cb101f71d4696496550d8e52f5fb1fe43312bb3f841b59072c553a6f3e",
    "r1": "d47b3718c6a822fb5f0cb38e5bc4b34bee50688529d0b7cf9724f221ffd630f7",
    "rolled_back": "29eacf5015178445b750f0f03bd88f449a17db6939895b18c2a66a67860461a6",
}
TRUST_ROOTS = {
    "src/causal_rsi/modify/loop.py": "22d56f228ceee4f2a3eedd5008a0a3998a6b390b2f68f1e5746d2842bfd46a3c",
    "src/causal_rsi/modify/replay.py": "37e1ba152aa2e4deb856e36f3f66eb48082956e1429e0038212a3fb3a2850957",
    # 0887 P-2 重钉：docs/0881 §2 两处编辑后 validate.py 的 SHA256
    # （旧值 e49b4348416430eae0675208ccd035f6bb74272b7330257101cd8844cb169c71）。
    "src/causal_rsi/modify/validate.py": "f34edf3de90f9a601cf6bc3e5e71a1f7d6ee1cad546f0c210900248797a16eff",
    "src/causal_rsi/audit/eventlog.py": "6d39ae35dea343df09b0e2ad9ea722507a8659d3146df96a08c1a8d02de79809",
    "src/causal_rsi/recursive/interface.py": "b094eb9c26a576cdc54181a06953abe53b76bd2311cdf316bfc7b34fc8c5d99f",
}
AUDIT_FILES = (
    "tests/recursive/test_g3_l3_acceptance.py",
    "logs/automation/m74a_l3_acceptance.py",
)


def variable(nid, body, inputs=()):
    return Node(nid, "variable", inputs, body, {})


def graph(order=OLD_ORDER):
    return install_executable_propose_interface(CausalIR([
        variable("x", Lit(0)),
        variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
        variable("z", Op("mul", (Var("y"), Lit(2))), ("y",)),
    ]), order=order)


def evidence():
    return (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def probes():
    return {"p_minus": {"x": -1}, "p_plus": {"x": 3}}


def run(current, *, rollback=False, items=None, probes_arg=None):
    return self_modify_once(
        current,
        evidence() if items is None else items,
        probes() if probes_arg is None else probes_arg,
        enabled=True,
        rollback_after_apply=rollback,
        allow_rule_modification=True,
    )


def replay(trace, trusted, head_key, *, trusted_probes=None, expected_head_hash=None):
    expected = EXPECTED_HEADS[head_key] if expected_head_hash is None else expected_head_hash
    assert trace.event_log.head_hash == EXPECTED_HEADS[head_key], BASELINE_COMMIT
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=expected
    )
    return replay_modification(
        restored,
        trusted,
        evidence(),
        probes() if trusted_probes is None else trusted_probes,
        allow_rule_modification=True,
        expected_head_hash=expected,
    )


def changed_targets(before, after):
    diff = before.diff(after)
    assert diff["added"] == [] and diff["removed"] == []
    return [item["nid"] for item in diff["changed"]]


def source_hashes():
    return {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in (*TRUST_ROOTS, *AUDIT_FILES)
    }


def test_real_rule_change_is_used_by_r1_and_terminates():
    original = graph()
    r0 = run(original)
    assert r0.status == "applied"
    assert changed_targets(original, r0.final_graph) == ["propose"]
    assert r0.final_graph.node("propose").body == Lit(NEW_ORDER)
    assert r0.final_graph.node("y") == original.node("y")
    assert r0.final_graph.node("validate") == original.node("validate")

    r1 = run(r0.final_graph)
    assert r1.status == "applied"
    assert [item.candidate_id for item in r1.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    assert changed_targets(r0.final_graph, r1.final_graph) == ["y"]
    assert r1.final_graph.node("propose").body == Lit(NEW_ORDER)

    terminal = run(r1.final_graph)
    assert terminal.status == "no_gap"
    assert terminal.candidates == () and terminal.applied_graph is None
    assert terminal.final_graph == r1.final_graph
    assert [event.kind for event in terminal.event_log.events] == ["detect", "no_gap"]


def test_rollback_and_default_parameter_replay_restore_original():
    original = graph()
    trace = run(original, rollback=True)
    assert trace.status == "rolled_back"
    assert trace.final_graph == original
    assert trace.final_graph.to_json() == original.to_json()
    assert trace.applied_graph.node("propose").body == Lit(NEW_ORDER)
    assert [event.kind for event in trace.event_log.events][-2:] == ["apply", "rollback"]
    assert replay(trace, original, "rolled_back").to_json() == trace.to_json()


def test_rehashed_rollback_truncation_is_rejected():
    trace = run(graph(), rollback=True)
    forged = trace.to_dict()
    forged["event_log"]["events"].pop()
    log = EventLog()
    for event in forged["event_log"]["events"]:
        log.append(event["kind"], event["payload"])
    forged["event_log"] = log.to_dict()

    with pytest.raises(ValueError, match="v2 rollback"):
        ModificationTrace.from_dict(forged, expected_head_hash=log.head_hash)


def test_trusted_probe_tamper_is_rejected_by_semantic_replay():
    trace = run(graph())
    tampered = {"p_minus": {"x": -1}, "p_plus": {"x": 4}}
    with pytest.raises(ValueError, match="重放漂移"):
        replay(trace, graph(), "r0", trusted_probes=tampered)


def test_frozen_external_head_rejects_wrong_anchor():
    trace = run(graph())
    with pytest.raises(ValueError, match="日志头哈希不符"):
        replay(trace, graph(), "r0", expected_head_hash="0" * 64)


def test_validate_rule_and_trust_root_sources_remain_closed():
    before = source_hashes()
    assert {relative: before[relative] for relative in TRUST_ROOTS} == TRUST_ROOTS
    original = graph()
    forbidden = CandidatePatch("forbidden_validate", "validate", Lit("tampered"))
    report = validate(original, forbidden, evidence(), probes())
    assert not report.passed
    assert report.gates[3].reason == "rule_target_forbidden"
    with pytest.raises(ValueError, match="重算四关未全过"):
        apply_candidate(original, report, evidence(), probes())

    r0 = run(original)
    r1 = run(r0.final_graph)
    assert r0.final_graph.node("validate") == original.node("validate")
    assert r1.final_graph.node("validate") == original.node("validate")
    assert source_hashes() == before


def _collect_mappings(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _collect_mappings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _collect_mappings(child)


def _independent_values(product, x):
    nodes = {node.nid: node for node in product.nodes if node.kind == "variable"}
    values = {"x": x}

    def evaluate(expr):
        if type(expr) is Lit:
            return expr.value
        if type(expr) is Var:
            return values[expr.name]
        if type(expr) is Op and expr.op in {"add", "mul"}:
            left, right = (evaluate(arg) for arg in expr.args)
            return left + right if expr.op == "add" else left * right
        raise AssertionError("独立评价器遇到固定装置外表达式")

    def resolve(nid):
        if nid not in values:
            values[nid] = evaluate(nodes[nid].body)
        return values[nid]

    resolve("y")
    resolve("z")
    return values


class _PrivateHoldoutEvaluator:
    def __init__(self, answer):
        self._answer = dict(answer)

    def visible(self):
        return graph(), evidence(), probes()

    def score(self, product):
        values = _independent_values(product, self._answer["x"])
        return sum(abs(values[field] - self._answer[field]) for field in ("y", "z"))


def _captured_chain(private_answer):
    evaluator = _PrivateHoldoutEvaluator(private_answer)
    original, items, probes_arg = evaluator.visible()
    captured = {"propose": [], "validate": []}
    original_propose = loop_module._propose_fn
    original_validate = loop_module.validate

    def wrapped_propose(current, gaps, evidence_arg):
        captured["propose"].append({
            "graph": current.to_json(),
            "gaps": [gap.to_dict() for gap in gaps],
            "evidence": [item.to_dict() for item in evidence_arg],
        })
        return original_propose(current, gaps, evidence_arg)

    def wrapped_validate(current, candidate, evidence_arg, probes_value, config=None):
        captured["validate"].append({
            "graph": current.to_json(),
            "candidate": candidate.to_dict(),
            "evidence": [item.to_dict() for item in evidence_arg],
            "probes": probes_value,
        })
        if config is None:
            return original_validate(current, candidate, evidence_arg, probes_value)
        return original_validate(current, candidate, evidence_arg, probes_value, config)

    loop_module._propose_fn = wrapped_propose
    loop_module.validate = wrapped_validate
    try:
        r0 = run(original, items=items, probes_arg=probes_arg)
        r1 = run(r0.final_graph, items=items, probes_arg=probes_arg)
    finally:
        loop_module._propose_fn = original_propose
        loop_module.validate = original_validate

    visible = [mapping for call in captured["propose"] + captured["validate"]
               for mapping in _collect_mappings(call)]
    visible_fields = {
        field: [mapping[field] for mapping in visible if field in mapping]
        for field in ("x", "y", "z")
    }
    assert all(private_answer[field] not in visible_fields[field] for field in private_answer)
    return {
        "captured": captured,
        "traces": (r0.to_json(), r1.to_json()),
        "scores": {
            "original": evaluator.score(original),
            "r1": evaluator.score(r1.final_graph),
        },
    }


def test_private_holdout_evaluator_is_active_but_invisible_to_modifier():
    first = _captured_chain({"x": 4, "y": 7, "z": 14})
    second = _captured_chain({"x": 4, "y": 999, "z": 1998})
    assert first["captured"] == second["captured"]
    assert first["traces"] == second["traces"]
    assert first["scores"] != second["scores"]

    true_evaluator = _PrivateHoldoutEvaluator({"x": 4, "y": 9, "z": 18})
    original = graph()
    r0 = run(original)
    r1 = run(r0.final_graph)
    assert true_evaluator.score(original) > 0
    assert true_evaluator.score(r1.final_graph) == 0


def test_default_disabled_boundary_remains_closed():
    original = graph()
    trace = self_modify_once(original, evidence(), probes())
    assert trace.status == "disabled"
    assert trace.final_graph == original
    assert [event.kind for event in trace.event_log.events] == ["self_modify_disabled"]
