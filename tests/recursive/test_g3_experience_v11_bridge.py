"""M7-4f V11 显式候选来源桥接契约。纲领坐标：Q1/Q7/L3。"""

from contextlib import contextmanager
import hashlib
import json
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
from causal_rsi.modify.propose import CandidatePatch, _quadratic_dispatch, propose as direct_propose
from causal_rsi.modify.validate import ValidationConfig, predict_call_count, reset_predict_counter
from causal_rsi.recursive import (
    install_executable_propose_interface,
    install_quadratic_propose_interface,
)


ROOT = Path(__file__).resolve().parents[2]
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


def apparatus():
    graph = install_quadratic_propose_interface(CausalIR([
        variable("x", Lit(0)),
        variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
        variable("z", Op("mul", (Var("y"), Lit(2))), ("y",)),
    ]))
    evidence = (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )
    return graph, evidence, detect(graph, evidence)


def probes():
    return {"p_minus": {"x": -1}, "p_plus": {"x": 3}}


def development_experience():
    graph, evidence, _ = apparatus()
    baseline = install_executable_propose_interface(CausalIR([
        variable("x", Lit(0)),
        variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
        variable("z", Op("mul", (Var("y"), Lit(2))), ("y",)),
    ]))
    trace = self_modify_once(
        baseline, evidence, probes(), enabled=True, allow_rule_modification=False
    )
    assert trace.status == "applied"
    return ProposalExperience.from_traces((trace,))


@contextmanager
def bound_bridge(experience, source=_quadratic_dispatch):
    previous_loop = loop_module._propose_fn
    previous_replay = replay_module._propose_fn
    proposer = experience_proposer(experience, candidate_source=source)
    loop_module._propose_fn = proposer
    replay_module._propose_fn = proposer
    try:
        yield proposer
    finally:
        loop_module._propose_fn = previous_loop
        replay_module._propose_fn = previous_replay


@contextmanager
def bound_source(source):
    previous_loop = loop_module._propose_fn
    previous_replay = replay_module._propose_fn
    loop_module._propose_fn = source
    replay_module._propose_fn = source
    try:
        yield
    finally:
        loop_module._propose_fn = previous_loop
        replay_module._propose_fn = previous_replay


def run_bridge(experience, source=_quadratic_dispatch):
    graph, evidence, _ = apparatus()
    with bound_bridge(experience, source):
        return self_modify_once(
            graph, evidence, probes(), enabled=True,
            allow_rule_modification=False,
            validation_config=ValidationConfig(13, 7, 4),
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


def test_explicit_source_is_called_once_and_preserves_pool_exactly():
    graph = install_executable_propose_interface(CausalIR([
        variable("x", Lit(0)),
        variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
    ]))
    evidence = (
        Evidence("h1", "history", {"x": 0}, {"y": 1}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5}),
    )
    gaps = detect(graph, evidence)
    calls = []
    expected = tuple(reversed(direct_propose(graph, gaps, evidence)))

    def source(current_graph, current_gaps, current_evidence):
        calls.append((current_graph, current_gaps, current_evidence))
        return expected

    proposer = experience_proposer(
        ProposalExperience.from_traces(()), candidate_source=source
    )
    actual = proposer(graph, gaps, evidence)

    assert len(calls) == 1
    assert calls[0][0] is graph
    assert calls[0][1] is gaps
    assert calls[0][2] is evidence
    assert [item.candidate_id for item in actual] == [
        "affine_fit", "counterexample_offset"
    ]
    assert [item.to_json() for item in actual] == [item.to_json() for item in expected]


def test_candidate_source_boundary_rejects_invalid_values_without_fallback():
    empty = ProposalExperience.from_traces(())
    for invalid in (True, "propose", object()):
        with pytest.raises(TypeError, match="candidate_source"):
            experience_proposer(empty, candidate_source=invalid)

    graph, evidence, gaps = apparatus()
    valid = _quadratic_dispatch(graph, gaps, evidence)
    class DerivedCandidate(CandidatePatch):
        pass

    invalid_pools = (
        list(valid),
        (item for item in valid),
        (object(),),
        (DerivedCandidate(valid[0].candidate_id, valid[0].target, valid[0].body),),
        (valid[0], valid[0]),
    )
    for pool in invalid_pools:
        proposer = experience_proposer(empty, candidate_source=lambda *args: pool)
        with pytest.raises((TypeError, ValueError)):
            proposer(graph, gaps, evidence)

    proposer = experience_proposer(empty, candidate_source=lambda *args: ())
    assert proposer(graph, gaps, evidence) == ()

    def broken(*args):
        raise KeyError("source failure")

    with pytest.raises(KeyError, match="source failure"):
        experience_proposer(empty, candidate_source=broken)(graph, gaps, evidence)


def test_real_development_experience_only_reorders_v11_candidates():
    graph, evidence, gaps = apparatus()
    empty = ProposalExperience.from_traces(())
    learned = development_experience()
    baseline = experience_proposer(empty, candidate_source=_quadratic_dispatch)(
        graph, gaps, evidence
    )
    reordered = experience_proposer(learned, candidate_source=_quadratic_dispatch)(
        graph, gaps, evidence
    )

    assert learned.rank("affine_fit") == (1, 1, 0)
    assert learned.rank("counterexample_offset") == (0, 0, -1)
    assert [item.candidate_id for item in baseline] == [
        "quadratic_fit", "counterexample_offset", "affine_fit"
    ]
    assert [item.candidate_id for item in reordered] == [
        "affine_fit", "quadratic_fit", "counterexample_offset"
    ]
    assert {item.candidate_id: item.to_json() for item in reordered} == {
        item.candidate_id: item.to_json() for item in baseline
    }


def test_v11_ab_ba_is_equal_budget_and_selects_distinct_products():
    arms = {"A": ProposalExperience.from_traces(()), "B": development_experience()}
    answer = {"x": 4, "y": 10, "z": 20}
    blocks = {}
    for block_order in (("A", "B"), ("B", "A")):
        block = {}
        for name in block_order:
            reset_predict_counter()
            trace = run_bridge(arms[name])
            block[name] = {
                "trace": trace,
                "candidate_order": [item.candidate_id for item in trace.candidates],
                "passed_ids": [
                    report.candidate.candidate_id
                    for report in trace.validations if report.passed
                ],
                "applied_id": next(
                    event.payload["candidate"]["candidate_id"]
                    for event in trace.event_log.events if event.kind == "apply"
                ),
                "validation_count": len(trace.validations),
                "apply_count": sum(
                    event.kind == "apply" for event in trace.event_log.events
                ),
                "predict_calls": predict_call_count(),
                "config": trace.validation_config.to_dict(),
                "score": independent_score(trace.final_graph, answer),
            }
        blocks["".join(block_order)] = block

    for name in ("A", "B"):
        assert blocks["AB"][name]["trace"].to_json() == blocks["BA"][name]["trace"].to_json()
        observed = blocks["AB"][name]
        assert observed["config"] == {"max_total_ast_nodes": 13, "max_node_ast_nodes": 7, "max_total_ops": 4}
        assert observed["candidate_order"] == (
            ["quadratic_fit", "counterexample_offset", "affine_fit"]
            if name == "A" else
            ["affine_fit", "quadratic_fit", "counterexample_offset"]
        )
        assert observed["validation_count"] == 3
        assert observed["apply_count"] == 1
        assert observed["trace"].status == "applied"

    assert blocks["AB"]["A"]["passed_ids"] == ["quadratic_fit", "affine_fit"]
    assert blocks["AB"]["B"]["passed_ids"] == ["affine_fit", "quadratic_fit"]
    assert {
        item.candidate_id: item.to_json() for item in blocks["AB"]["A"]["trace"].candidates
    } == {
        item.candidate_id: item.to_json() for item in blocks["AB"]["B"]["trace"].candidates
    }
    assert blocks["AB"]["A"]["applied_id"] == "quadratic_fit"
    assert blocks["AB"]["B"]["applied_id"] == "affine_fit"
    assert blocks["AB"]["A"]["score"] == 21
    assert blocks["AB"]["B"]["score"] == 3
    assert blocks["AB"]["A"]["trace"].final_graph.to_json() != blocks["AB"]["B"]["trace"].final_graph.to_json()

    summary = {
        name: {key: value for key, value in blocks["AB"][name].items() if key != "trace"}
        for name in ("A", "B")
    }
    summary["ab_ba_trace_equal"] = {
        name: blocks["AB"][name]["trace"].to_json() == blocks["BA"][name]["trace"].to_json()
        for name in ("A", "B")
    }
    print("M7_4F_AB_BA " + json.dumps(summary, ensure_ascii=False, sort_keys=True))


def test_matching_bridge_replays_and_three_mismatches_drift():
    empty = ProposalExperience.from_traces(())
    learned = development_experience()
    graph, evidence, _ = apparatus()

    def replay_with(trace, experience, source):
        restored = ModificationTrace.from_json(
            trace.to_json(), expected_head_hash=trace.event_log.head_hash
        )
        with bound_bridge(experience, source):
            return replay_modification(
                restored, graph, evidence, probes(),
                allow_rule_modification=False,
                expected_head_hash=trace.event_log.head_hash,
            )

    for experience in (empty, learned):
        trace = run_bridge(experience)
        assert replay_with(trace, experience, _quadratic_dispatch).to_json() == trace.to_json()

    learned_trace = run_bridge(learned)
    mismatches = (
        (learned_trace, learned, direct_propose),
        (learned_trace, empty, _quadratic_dispatch),
        (run_bridge(empty), empty, lambda *args: tuple(reversed(_quadratic_dispatch(*args)))),
    )
    for trace, experience, source in mismatches:
        with pytest.raises(ValueError, match="重放漂移"):
            replay_with(trace, experience, source)

    assert loop_module._propose_fn is direct_propose
    assert replay_module._propose_fn is direct_propose


def test_omitted_source_keeps_baseline_propose_even_on_v11_graph():
    baseline = install_executable_propose_interface(CausalIR([
        variable("x", Lit(0)),
        variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
        variable("z", Op("mul", (Var("y"), Lit(2))), ("y",)),
    ]))
    baseline_evidence = (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )
    baseline_gaps = detect(baseline, baseline_evidence)
    expected = direct_propose(baseline, baseline_gaps, baseline_evidence)
    actual = experience_proposer(ProposalExperience.from_traces(()))(
        baseline, baseline_gaps, baseline_evidence
    )
    assert [item.to_json() for item in actual] == [item.to_json() for item in expected]

    graph, evidence, gaps = apparatus()
    with pytest.raises(KeyError, match="quadratic_fit"):
        direct_propose(graph, gaps, evidence)
    with pytest.raises(KeyError, match="quadratic_fit"):
        experience_proposer(ProposalExperience.from_traces(()))(
            graph, gaps, evidence
        )


def test_private_answer_changes_only_independent_score():
    experience = development_experience()

    def captured_run(answer):
        graph, evidence, _ = apparatus()
        captured = {"source": [], "validate": []}

        def source(current_graph, gaps, items):
            captured["source"].append((
                current_graph.to_json(),
                tuple(gap.to_json() for gap in gaps),
                tuple(item.to_json() for item in items),
            ))
            return _quadratic_dispatch(current_graph, gaps, items)

        with bound_bridge(experience, source):
            base_validate = loop_module.validate

            def wrapped_validate(current, candidate, items, probes_value, config=None):
                captured["validate"].append((
                    current.to_json(), candidate.to_json(),
                    tuple(item.to_json() for item in items),
                    probes_value, config.to_dict(),
                ))
                return base_validate(current, candidate, items, probes_value, config)

            loop_module.validate = wrapped_validate
            try:
                trace = self_modify_once(
                    graph, evidence, probes(), enabled=True,
                    allow_rule_modification=False,
                    validation_config=ValidationConfig(13, 7, 4),
                )
            finally:
                loop_module.validate = base_validate
        return {
            "captured": captured,
            "trace": trace.to_json(),
            "experience": experience.to_dict(),
            "score": independent_score(trace.final_graph, answer),
        }

    first = captured_run({"x": 4, "y": 10, "z": 20})
    second = captured_run({"x": 4, "y": 999, "z": 1998})
    assert first["score"] != second["score"]
    assert first["captured"] == second["captured"]
    assert first["trace"] == second["trace"]
    assert first["experience"] == second["experience"]


def test_bridge_adds_no_validation_apply_or_predict_calls_and_trust_roots_hold():
    empty = ProposalExperience.from_traces(())
    graph, evidence, _ = apparatus()
    observations = {}
    for name in ("direct", "bridge"):
        reset_predict_counter()
        if name == "direct":
            with bound_source(_quadratic_dispatch):
                trace = self_modify_once(
                    graph, evidence, probes(), enabled=True,
                    allow_rule_modification=False,
                    validation_config=ValidationConfig(13, 7, 4),
                )
        else:
            trace = run_bridge(empty)
        observations[name] = {
            "candidates": [item.to_json() for item in trace.candidates],
            "validations": len(trace.validations),
            "applies": sum(event.kind == "apply" for event in trace.event_log.events),
            "predict_calls": predict_call_count(),
        }
    assert observations["direct"] == observations["bridge"]
    assert observations["bridge"]["validations"] == 3
    assert observations["bridge"]["applies"] == 1
    assert observations["bridge"]["predict_calls"] == 48
    assert ValidationConfig().to_dict() == {
        "max_total_ast_nodes": 11, "max_node_ast_nodes": 5, "max_total_ops": 3
    }
    assert loop_module._propose_fn is direct_propose
    assert replay_module._propose_fn is direct_propose
    assert {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in TRUST_ROOTS
    } == TRUST_ROOTS
