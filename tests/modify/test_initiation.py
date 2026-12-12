"""docs/0089 的三臂发起因子判别、审计与独立复现契约。Q7+Q1/L2。"""

import pytest

from causal_rsi.audit import EventLog
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import Evidence, ValidationConfig, variable_projection
from causal_rsi.modify.initiation import (
    InitiationTrace,
    replay_initiation,
    run_initiation,
)
from causal_rsi.reason import predict
from causal_rsi.recursive import install_readonly_recursive_interface


MODES = ("gap_conditioned", "external_prompt", "always_on")
CELLS = ((False, False), (False, True), (True, False), (True, True))
EXPECTED = {
    "gap_conditioned": (False, False, True, True),
    "external_prompt": (False, True, False, True),
    "always_on": (True, True, True, True),
}


def variable(nid, body, inputs=()):
    return Node(nid, "variable", inputs, body, {})


def scene(which):
    if which == "B1":
        graph = install_readonly_recursive_interface(CausalIR([
            variable("x", Lit(0)),
            variable("y", Op("add", (Var("x"), Lit(1))), ("x",)),
            variable("z", Op("mul", (Var("y"), Lit(2))), ("y",)),
        ]))
        history = Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2})
        gap = Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10})
        covered = Evidence("c0", "counterexample", {"x": 2}, {"y": 3, "z": 6})
        return graph, history, gap, covered, {"p_minus": {"x": -1}, "p_plus": {"x": 3}}, (7, 14)
    if which == "B2":
        graph = install_readonly_recursive_interface(CausalIR([
            variable("x", Lit(0)),
            variable("y", Op("add", (Var("x"), Lit(5))), ("x",)),
            variable("z", Op("mul", (Var("y"), Lit(3))), ("y",)),
        ]))
        history = Evidence("h2", "history", {"x": 2}, {"y": 7, "z": 21})
        gap = Evidence("c2", "counterexample", {"x": 5}, {"y": 13, "z": 39})
        covered = Evidence("c0", "counterexample", {"x": 5}, {"y": 10, "z": 30})
        return graph, history, gap, covered, {"p2": {"x": 4}}, (11, 33)
    raise ValueError(which)


def inputs(which, gap_present):
    graph, history, gap, covered, probes, prediction = scene(which)
    evidence = (history, gap if gap_present else covered)
    return graph, evidence, probes, prediction


def run(which, mode, gap_present, prompt, *, enabled=True):
    graph, evidence, probes, _ = inputs(which, gap_present)
    return run_initiation(
        graph,
        evidence,
        probes,
        mode=mode,
        external_prompt=prompt,
        enabled=enabled,
        rollback_after_apply=True,
        validation_config=ValidationConfig(),
    )


def replay(trace, which, mode, gap_present, prompt, *, enabled=True):
    graph, evidence, probes, _ = inputs(which, gap_present)
    restored = InitiationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )
    return replay_initiation(
        restored,
        graph,
        evidence,
        probes,
        mode=mode,
        external_prompt=prompt,
        enabled=enabled,
        rollback_after_apply=True,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash,
    )


def test_a1_a2_exact_factor_tables_and_inner_terminals_two_scenes():
    for which in ("B1", "B2"):
        _, _, _, prediction = inputs(which, False)
        for mode in MODES:
            observed = []
            for gap_present, prompt in CELLS:
                trace = run(which, mode, gap_present, prompt)
                initiated = EXPECTED[mode][CELLS.index((gap_present, prompt))]
                observed.append(trace.status == "initiated")
                assert trace.mode == mode and trace.external_prompt is prompt
                assert len(trace.gaps) == (1 if gap_present else 0)
                if not initiated:
                    assert trace.status == "not_initiated"
                    assert trace.modification is None
                    assert [e.kind for e in trace.event_log.events] == ["initiation_decision"]
                    continue
                inner = trace.modification
                assert inner is not None
                assert [e.kind for e in trace.event_log.events] == [
                    "initiation_decision", "modification_complete"
                ]
                assert inner.status == ("rolled_back" if gap_present else "no_gap")
                assert inner.final_graph == inner.original_graph
                if gap_present:
                    assert [c.candidate_id for c in inner.candidates] == [
                        "counterexample_offset", "affine_fit"
                    ]
                    assert [r.passed for r in inner.validations] == [False, True]
                    probe_id = "p_plus" if which == "B1" else "p2"
                    values = predict(
                        variable_projection(inner.applied_graph),
                        inputs(which, True)[2][probe_id],
                    ).values
                    assert (values["y"], values["z"]) == prediction
                else:
                    assert inner.candidates == () and inner.applied_graph is None
            assert tuple(observed) == EXPECTED[mode]


def test_a3_prompt_cannot_change_inner_gap_conditioned_modification():
    for which in ("B1", "B2"):
        without_prompt = run(which, "gap_conditioned", True, False)
        with_prompt = run(which, "gap_conditioned", True, True)
        assert without_prompt.modification.to_json() == with_prompt.modification.to_json()
        assert without_prompt.to_json() != with_prompt.to_json()


def test_a4_disabled_noop_input_immutability_and_strict_flags():
    for which in ("B1", "B2"):
        for mode in MODES:
            for gap_present, prompt in CELLS:
                graph, evidence, probes, _ = inputs(which, gap_present)
                before = graph.to_json()
                trace = run_initiation(
                    graph, evidence, probes, mode=mode, external_prompt=prompt
                )
                assert trace.status == "disabled"
                assert trace.modification is None and trace.gaps == ()
                assert [e.kind for e in trace.event_log.events] == ["initiation_disabled"]
                assert graph.to_json() == before
        graph, evidence, probes, _ = inputs(which, True)
        with pytest.raises(ValueError, match="mode"):
            run_initiation(graph, evidence, probes, mode="self_directed")
        with pytest.raises(TypeError, match="external_prompt"):
            run_initiation(graph, evidence, probes, external_prompt=1)


def test_a5_double_run_json_roundtrip_and_trusted_replay_zero_drift():
    for which in ("B1", "B2"):
        for mode in MODES:
            for gap_present, prompt in CELLS:
                first = run(which, mode, gap_present, prompt)
                second = run(which, mode, gap_present, prompt)
                assert second.to_json() == first.to_json()
                assert second.event_log.head_hash == first.event_log.head_hash
                replayed = replay(first, which, mode, gap_present, prompt)
                assert replayed.to_json() == first.to_json()
                assert replayed.event_log.head_hash == first.event_log.head_hash


def test_a5_rehashed_inner_head_tamper_and_truncation_are_rejected():
    trace = run("B1", "gap_conditioned", True, False)
    forged = trace.to_dict()
    forged["event_log"]["events"][1]["payload"]["modification_head_hash"] = "0" * 64
    rehashed = EventLog()
    for event in forged["event_log"]["events"]:
        rehashed.append(event["kind"], event["payload"])
    forged["event_log"] = rehashed.to_dict()
    rehashed.verify(expected_head_hash=rehashed.head_hash)
    forged_trace = InitiationTrace.from_dict(
        forged, expected_head_hash=rehashed.head_hash
    )
    with pytest.raises(ValueError, match="重放漂移"):
        replay(forged_trace, "B1", "gap_conditioned", True, False)

    truncated = trace.to_dict()
    truncated["event_log"]["events"].pop()
    with pytest.raises(ValueError, match="日志头哈希不符"):
        InitiationTrace.from_dict(
            truncated, expected_head_hash=trace.event_log.head_hash
        )


def test_strict_json_fields_and_disabled_replay():
    trace = run("B2", "always_on", False, True, enabled=False)
    replayed = replay(trace, "B2", "always_on", False, True, enabled=False)
    assert replayed.to_json() == trace.to_json()
    forged = trace.to_dict()
    forged["unexpected"] = True
    with pytest.raises(ValueError, match="字段不符"):
        InitiationTrace.from_dict(forged)
