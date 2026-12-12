"""M7-4b 只读经验投影与候选重排契约。纲领坐标：Q1/Q7/L3。"""

from contextlib import contextmanager
import hashlib
from pathlib import Path

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    detect,
    replay_modification,
    self_modify_once,
)
from causal_rsi.modify import loop as loop_module
from causal_rsi.modify import replay as replay_module
from causal_rsi.modify.experience import ProposalExperience, experience_proposer
from causal_rsi.modify.propose import propose as direct_propose
from causal_rsi.modify.validate import predict_call_count, reset_predict_counter
from causal_rsi.recursive import install_executable_propose_interface


ROOT = Path(__file__).resolve().parents[2]
OLD_ORDER = "counterexample_offset,affine_fit"
TRUST_ROOTS = {
    "src/causal_rsi/modify/loop.py": "22d56f228ceee4f2a3eedd5008a0a3998a6b390b2f68f1e5746d2842bfd46a3c",
    "src/causal_rsi/modify/replay.py": "37e1ba152aa2e4deb856e36f3f66eb48082956e1429e0038212a3fb3a2850957",
    # 0887 P-2 重钉：docs/0881 §2 两处编辑后 validate.py 的 SHA256
    # （旧值 e49b4348416430eae0675208ccd035f6bb74272b7330257101cd8844cb169c71）。
    "src/causal_rsi/modify/validate.py": "f34edf3de90f9a601cf6bc3e5e71a1f7d6ee1cad546f0c210900248797a16eff",
    "src/causal_rsi/audit/eventlog.py": "6d39ae35dea343df09b0e2ad9ea722507a8659d3146df96a08c1a8d02de79809",
    "src/causal_rsi/recursive/interface.py": "b094eb9c26a576cdc54181a06953abe53b76bd2311cdf316bfc7b34fc8c5d99f",
}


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


def development_trace():
    return self_modify_once(
        graph(), evidence(), probes(), enabled=True, allow_rule_modification=False
    )


def learned_experience():
    return ProposalExperience.from_traces((development_trace(),))


@contextmanager
def bound_proposer(experience):
    previous_loop = loop_module._propose_fn
    previous_replay = replay_module._propose_fn
    proposer = experience_proposer(experience)
    loop_module._propose_fn = proposer
    replay_module._propose_fn = proposer
    try:
        yield proposer
    finally:
        loop_module._propose_fn = previous_loop
        replay_module._propose_fn = previous_replay


def run_once(*, recursive=False, experience=None):
    selected = ProposalExperience.from_traces(()) if experience is None else experience
    with bound_proposer(selected):
        return self_modify_once(
            graph(), evidence(), probes(), enabled=True,
            allow_rule_modification=recursive,
        )


def independent_score(product, answer):
    nodes = {node.nid: node for node in product.nodes if node.kind == "variable"}
    values = {"x": answer["x"]}

    def evaluate(expr):
        if type(expr) is Lit:
            return expr.value
        if type(expr) is Var:
            return values[expr.name]
        if type(expr) is Op and expr.op in {"add", "mul"}:
            left, right = (evaluate(arg) for arg in expr.args)
            return left + right if expr.op == "add" else left * right
        raise AssertionError("独立评价器遇到固定装置外表达式")

    values["y"] = evaluate(nodes["y"].body)
    values["z"] = evaluate(nodes["z"].body)
    return sum(abs(values[field] - answer[field]) for field in ("y", "z"))


def test_experience_projection_is_deterministic_immutable_and_checked():
    first = development_trace()
    terminal = self_modify_once(
        first.final_graph, evidence(), probes(), enabled=True,
        allow_rule_modification=False,
    )
    forward = ProposalExperience.from_traces((first, terminal))
    reverse = ProposalExperience.from_traces((terminal, first))
    assert forward.to_dict() == reverse.to_dict()
    assert forward.digest == reverse.digest
    assert forward.source_heads == tuple(sorted((first.event_log.head_hash, terminal.event_log.head_hash)))

    snapshot = forward.to_dict()
    snapshot["records"].clear()
    assert forward.to_dict()["records"]
    assert forward.rank("affine_fit") == (1, 1, 0)
    assert forward.rank("counterexample_offset") == (0, 0, -1)
    assert forward.rank("unknown") == (0, 0, 0)

    with pytest.raises(ValueError, match="重复"):
        ProposalExperience.from_traces((first, first))

    forged = first.to_dict()
    forged["event_log"]["events"][0]["payload"]["gaps"] = []
    with pytest.raises(ValueError, match="哈希不符"):
        ModificationTrace.from_dict(forged)
    with pytest.raises(TypeError, match="ProposalExperience"):
        experience_proposer(object())


def test_empty_experience_preserves_baseline_candidates_exactly():
    original = graph()
    gaps = detect(original, evidence())
    expected = direct_propose(original, gaps, evidence())
    with bound_proposer(ProposalExperience.from_traces(())) as proposer:
        actual = proposer(original, gaps, evidence())
    assert [item.to_json() for item in actual] == [item.to_json() for item in expected]
    assert [item.candidate_id for item in actual] == [
        "counterexample_offset", "affine_fit"
    ]


def test_applied_history_reorders_without_changing_candidate_set_or_bodies():
    original = graph()
    gaps = detect(original, evidence())
    baseline = direct_propose(original, gaps, evidence())
    with bound_proposer(learned_experience()) as proposer:
        learned = proposer(original, gaps, evidence())
    assert [item.candidate_id for item in learned] == [
        "affine_fit", "counterexample_offset"
    ]
    assert {item.candidate_id: item.to_json() for item in learned} == {
        item.candidate_id: item.to_json() for item in baseline
    }


def test_equal_upper_budget_and_private_product_are_reported_separately():
    answer = {"x": 4, "y": 9, "z": 18}
    observations = {}
    for name, experience in (
        ("old", ProposalExperience.from_traces(())),
        ("new", learned_experience()),
    ):
        reset_predict_counter()
        trace = run_once(experience=experience)
        observations[name] = {
            "config": trace.validation_config.to_dict(),
            "candidate_ids": sorted(item.candidate_id for item in trace.candidates),
            "candidate_count": len(trace.candidates),
            "apply_count": sum(event.kind == "apply" for event in trace.event_log.events),
            "validation_count": len(trace.validations),
            "predict_calls": predict_call_count(),
            "score": independent_score(trace.final_graph, answer),
            "status": trace.status,
        }
    assert observations["old"]["config"] == observations["new"]["config"]
    assert observations["old"]["candidate_ids"] == observations["new"]["candidate_ids"]
    assert observations["old"]["candidate_count"] == observations["new"]["candidate_count"] == 2
    assert observations["old"]["apply_count"] == observations["new"]["apply_count"] == 1
    assert observations["old"]["score"] == observations["new"]["score"] == 0
    assert observations["old"]["status"] == observations["new"]["status"] == "applied"


def _captured_run(experience, private_answer):
    original = graph()
    captured = {"propose": [], "validate": []}
    with bound_proposer(experience) as selected:
        base_proposer = selected
        base_validate = loop_module.validate

        def wrapped_proposer(current, gaps, items):
            captured["propose"].append((current.to_json(), tuple(gap.to_json() for gap in gaps), tuple(item.to_json() for item in items)))
            return base_proposer(current, gaps, items)

        def wrapped_validate(current, candidate, items, probes_value, config=None):
            captured["validate"].append((current.to_json(), candidate.to_json(), tuple(item.to_json() for item in items), probes_value, config.to_dict()))
            return base_validate(current, candidate, items, probes_value, config)

        loop_module._propose_fn = wrapped_proposer
        loop_module.validate = wrapped_validate
        try:
            trace = self_modify_once(
                original, evidence(), probes(), enabled=True,
                allow_rule_modification=False,
            )
        finally:
            loop_module.validate = base_validate
    return {
        "captured": captured,
        "trace": trace.to_json(),
        "experience": experience.to_dict(),
        "score": independent_score(trace.final_graph, private_answer),
    }


def test_private_answer_changes_score_but_not_modifier_inputs_or_traces():
    first = _captured_run(learned_experience(), {"x": 4, "y": 9, "z": 18})
    second = _captured_run(learned_experience(), {"x": 4, "y": 999, "z": 1998})
    assert first["score"] != second["score"]
    assert first["captured"] == second["captured"]
    assert first["trace"] == second["trace"]
    assert first["experience"] == second["experience"]


def test_matching_experience_replays_and_wrong_experience_drifts():
    experience = learned_experience()
    trace = run_once(recursive=True, experience=experience)
    head = trace.event_log.head_hash
    restored = ModificationTrace.from_json(trace.to_json(), expected_head_hash=head)
    with bound_proposer(experience):
        replayed = replay_modification(
            restored, graph(), evidence(), probes(),
            allow_rule_modification=True, expected_head_hash=head,
        )
    assert replayed.to_json() == trace.to_json()

    with bound_proposer(ProposalExperience.from_traces(())):
        with pytest.raises(ValueError, match="重放漂移"):
            replay_modification(
                restored, graph(), evidence(), probes(),
                allow_rule_modification=True, expected_head_hash=head,
            )


def test_default_binding_and_trust_roots_remain_unchanged():
    assert loop_module._propose_fn is direct_propose
    assert replay_module._propose_fn is direct_propose
    assert {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in TRUST_ROOTS
    } == TRUST_ROOTS
