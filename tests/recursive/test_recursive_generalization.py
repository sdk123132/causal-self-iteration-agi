"""docs/0013 的第二同形 SCM 与直接 M1 开销对照。纲领坐标：Q2/L2。"""

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
    variable_projection,
)
from causal_rsi.reason import predict
from causal_rsi.recursive import install_executable_propose_interface

OLD = "counterexample_offset,affine_fit"
NEW = "affine_fit,counterexample_offset"


def graph(order=OLD):
    return install_executable_propose_interface(CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(5))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(3))), {}),
    ]), order=order)


def evidence():
    return (
        Evidence("h2", "history", {"x": 2}, {"y": 7, "z": 21}),
        Evidence("c2", "counterexample", {"x": 5}, {"y": 13, "z": 39}),
    )


def probes():
    return {"p2": {"x": 4}}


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


def test_second_scm_r0_r1_replay_zero_drift_and_terminal():
    r0 = run(graph())
    assert r0.status == "applied"
    assert [item.candidate_id for item in r0.candidates] == [
        "counterexample_offset", "affine_fit", "prefer_first_valid_affine_fit"
    ]
    assert [item.passed for item in r0.validations] == [False, True, True]
    assert r0.validations[0].gates[1].reason == "history_coverage_regressed"
    assert r0.final_graph.diff(graph())["changed"][0]["nid"] == "propose"
    assert r0.final_graph.node("y") == graph().node("y")
    assert replay(r0, graph()).to_json() == r0.to_json()
    r0_second = run(graph())
    assert r0_second.to_json() == r0.to_json()
    assert r0_second.event_log.head_hash == r0.event_log.head_hash

    trusted_a = CausalIR.from_json(graph(NEW).to_json())
    assert trusted_a.content_hash() == r0.final_graph.content_hash()
    r1 = run(trusted_a)
    assert r1.status == "applied"
    assert [item.candidate_id for item in r1.candidates] == ["affine_fit", "counterexample_offset"]
    assert [item.passed for item in r1.validations] == [True, False]
    assert r1.final_graph.diff(trusted_a)["changed"][0]["nid"] == "y"
    assert r1.final_graph.node("y").body == Op("add", (
        Op("mul", (Var("x"), Lit(2))), Lit(3)
    ))
    assert predict(variable_projection(r1.final_graph), {"x": 4}).values == {
        "x": 4, "y": 11, "z": 33
    }
    assert replay(r1, graph(NEW)).to_json() == r1.to_json()
    r1_second = run(graph(NEW))
    assert r1_second.to_json() == r1.to_json()
    assert r1_second.event_log.head_hash == r1.event_log.head_hash

    terminal = run(CausalIR.from_json(r1.final_graph.to_json()))
    assert terminal.status == "no_gap"
    assert terminal.applied_graph is None and terminal.candidates == ()


def test_direct_m1_has_same_variable_result_and_preregistered_lower_cost():
    direct = run(graph(), rule_flag=False)
    r0 = run(graph())
    r1 = run(graph(NEW))

    assert direct.status == r1.status == "applied"
    assert direct.to_dict()["schema"] == "causal-rsi-modification-trace-v1"
    assert direct.final_graph.diff(graph())["changed"][0]["nid"] == "y"
    assert predict(variable_projection(direct.final_graph), {"x": 4}).values == {
        "x": 4, "y": 11, "z": 33
    }
    assert variable_projection(direct.final_graph).to_json() == variable_projection(r1.final_graph).to_json()
    assert variable_projection(direct.final_graph).content_hash() == variable_projection(r1.final_graph).content_hash()
    direct_variables = {n.nid: n for n in direct.final_graph.nodes if n.kind == "variable"}
    recursive_variables = {n.nid: n for n in r1.final_graph.nodes if n.kind == "variable"}
    assert direct_variables == recursive_variables
    assert direct.final_graph.node("propose").body == Lit(OLD)
    assert r1.final_graph.node("propose").body == Lit(NEW)

    direct_events = len(direct.event_log.events)
    recursive_events = len(r0.event_log.events) + len(r1.event_log.events)
    direct_validations = len(direct.validations)
    recursive_validations = len(r0.validations) + len(r1.validations)
    direct_candidates = len(direct.candidates)
    recursive_candidates = len(r0.candidates) + len(r1.candidates)
    direct_applies = sum(e.kind == "apply" for e in direct.event_log.events)
    recursive_applies = sum(
        e.kind == "apply" for trace in (r0, r1) for e in trace.event_log.events
    )
    # 0013 冻结的事件清单为 R0=7、R1=5，总数是12；表中13/+8为算术笔误，0014如实更正。
    assert (direct_events, recursive_events, recursive_events - direct_events) == (5, 12, 7)
    assert (direct_validations, recursive_validations, recursive_validations - direct_validations) == (2, 5, 3)
    assert (direct_candidates, recursive_candidates, recursive_candidates - direct_candidates) == (2, 5, 3)
    assert (direct_applies, recursive_applies, recursive_applies - direct_applies) == (1, 2, 1)
