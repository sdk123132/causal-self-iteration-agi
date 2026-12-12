"""0337：版本化候选因果状态契约。"""
import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.reason.discovery import CandidateState, observation_errors

A = 2
ACTIONS = ({"z": 10.0}, {"y": float(A)}, {"x": 1.0})


def graph(kind: str, *, duplicate: bool = False) -> CausalIR:
    if kind in {"A", "C"}:
        z = Op("add" if kind == "A" else "sub", (Var("y"), Var("x")))
        return CausalIR([
            Node("x", "variable", (), Lit(0.0), {}),
            Node("y", "variable", ("x",), Op("mul", (Var("x"), Lit(A))), {}),
            Node("z", "variable", ("x", "y"), z, {"duplicate": duplicate}),
        ])
    return CausalIR([
        Node("y", "variable", (), Lit(0.0), {}),
        Node("x", "variable", ("y",), Op("div", (Var("y"), Lit(A))), {}),
        Node("z", "variable", ("x", "y"), Op("add", (Var("y"), Var("x"))), {}),
    ])


def observations(kind: str) -> list[dict[str, float]]:
    model = graph(kind)
    from causal_rsi.reason import predict
    result = []
    for x in (-2.0, -1.0, 0.0, 1.0, 2.0):
        root = {"x": x} if kind in {"A", "C"} else {"y": A * x}
        values = predict(model, root).values
        result.append({"x": values["x"], "y": values["y"], "z": values["z"]})
    return result


def environment(kind: str, action: dict[str, float]) -> dict[str, float]:
    """独立解析答案，不调用 intervene。"""
    if "z" in action:
        return {"x": 0.0, "y": 0.0, "z": action["z"]}
    if "x" in action:
        return {"x": 1.0, "y": float(A) if kind == "A" else 0.0, "z": float(A + 1) if kind == "A" else 1.0}
    return {"x": 0.0 if kind == "A" else 1.0, "y": float(A), "z": float(A) if kind == "A" else float(A + 1)}


def state(kinds=("A", "B", "C")) -> CandidateState:
    return CandidateState({kind: graph(kind) for kind in kinds}, trusted=graph("A"))


def test_observation_shrinks_without_forced_unique_choice():
    current = state()
    for sample in observations("B"):
        current = current.filter_observations([sample])
    assert current.candidate_ids == ("A", "B")
    decision = current.adopt()
    assert decision["status"] == "abstain"
    assert decision["graph"].to_json() == graph("A").to_json()


def test_observation_negative_control_can_arbitrarily_pick_wrong_model():
    errors = observation_errors(state().candidates, observations("B"))
    assert errors == {"A": 0.0, "B": 0.0, "C": 12.0}
    assert min(errors, key=lambda nid: (errors[nid], nid)) == "A"


def test_adaptive_intervention_skips_noninformative_action():
    diagnostics = state().filter_observations(observations("B")).intervention_diagnostics(ACTIONS)
    assert [item["distinct_outcomes"] for item in diagnostics] == [1, 2, 2]
    assert state().filter_observations(observations("B")).choose_intervention(ACTIONS) == {"y": float(A)}


def test_intervention_shrinks_to_true_model_and_adopts_it():
    current = state().filter_observations(observations("B"))
    action = current.choose_intervention(ACTIONS)
    current = current.filter_intervention(action, environment("B", action))
    assert current.candidate_ids == ("B",)
    decision = current.adopt()
    assert decision["status"] == "adopted"
    assert decision["candidate_id"] == "B"


def test_duplicate_models_abstain_without_intervention():
    current = CandidateState({"A": graph("A"), "A2": graph("A", duplicate=True)}, trusted=graph("B"))
    assert current.choose_intervention(ACTIONS) is None
    decision = current.adopt()
    assert decision["status"] == "abstain"
    assert decision["graph"].to_json() == graph("B").to_json()


def test_fixed_order_costs_two_while_adaptive_costs_one():
    fixed = state().filter_observations(observations("B"))
    fixed_count = 0
    for action in ACTIONS:
        fixed = fixed.filter_intervention(action, environment("B", action))
        fixed_count += 1
        if len(fixed.candidate_ids) == 1:
            break
    adaptive = state().filter_observations(observations("B"))
    action = adaptive.choose_intervention(ACTIONS)
    adaptive = adaptive.filter_intervention(action, environment("B", action))
    assert fixed_count == 2
    assert adaptive.candidate_ids == fixed.candidate_ids == ("B",)
    assert len(ACTIONS[:1]) == 1


def test_tampered_environment_outcome_is_not_silently_accepted():
    current = state()
    action = current.choose_intervention(ACTIONS)
    outcome = environment("B", action)
    outcome["z"] += 1.0
    current = current.filter_intervention(action, outcome)
    assert current.candidate_ids == ()
    assert current.adopt()["status"] == "abstain"


def test_multi_root_candidates_and_incomplete_outcomes_rejected():
    multi_root = CausalIR([
        Node("x", "variable", (), Lit(0.0), {}),
        Node("y", "variable", (), Lit(0.0), {}),
    ])
    with pytest.raises(ValueError, match="单外生根"):
        CandidateState({"bad": multi_root})
    with pytest.raises(ValueError, match="结果节点集合"):
        state().filter_intervention({"y": float(A)}, {"y": float(A)})


def test_candidate_and_trusted_graphs_are_snapshotted():
    candidates = {"A": graph("A")}
    trusted = graph("B")
    current = CandidateState(candidates, trusted=trusted)
    candidates.clear()
    assert current.candidate_ids == ("A",)
    assert current.adopt()["candidate_id"] == "A"
    assert current.history == ()


def test_history_is_deeply_isolated_from_caller_and_reader():
    history = [{"kind": "observation", "nested": {"ids": [1]}}]
    current = CandidateState({"A": graph("A")}, history=history)
    history[0]["nested"]["ids"].append(2)
    assert current.history[0]["nested"]["ids"] == [1]
    exported = current.history
    exported[0]["nested"]["ids"].append(3)
    assert current.history[0]["nested"]["ids"] == [1]


def test_incomplete_observation_is_rejected():
    with pytest.raises(ValueError, match="结果节点集合"):
        state().filter_observations([{"x": 1.0}])
    with pytest.raises(ValueError, match="结果节点集合"):
        state().filter_intervention({"y": float(A)}, {"x": 1.0, "y": float(A)})
