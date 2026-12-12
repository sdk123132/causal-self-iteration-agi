"""0340：主动识别策略契约。"""
import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.reason.active import run_identification
from causal_rsi.reason.discovery import CandidateState


def graph(kind: str) -> CausalIR:
    if kind == "A":
        return CausalIR([
            Node("x", "variable", (), Lit(0.0), {}),
            Node("y", "variable", ("x",), Op("mul", (Var("x"), Lit(2))), {}),
            Node("z", "variable", ("x", "y"), Op("add", (Var("y"), Var("x"))), {}),
        ])
    if kind == "B":
        return CausalIR([
            Node("y", "variable", (), Lit(0.0), {}),
            Node("x", "variable", ("y",), Op("div", (Var("y"), Lit(2))), {}),
            Node("z", "variable", ("x", "y"), Op("add", (Var("y"), Var("x"))), {}),
        ])
    return CausalIR([
        Node("x", "variable", (), Lit(0.0), {}),
        Node("y", "variable", ("x",), Op("mul", (Var("x"), Lit(2))), {}),
        Node("z", "variable", ("x", "y"), Op("add", (Var("x"), Var("y"))), {}),
    ])


def observations(kind: str) -> list[dict[str, float]]:
    result = []
    for x in (-2.0, -1.0, 0.0, 1.0, 2.0):
        y = 2.0 * x
        z = 3.0 * x if kind in {"A", "B"} else x
        result.append({"x": x, "y": y, "z": z})
    return result


def environment(kind: str, action: dict[str, float]) -> dict[str, float]:
    if "z" in action:
        return {"x": 0.0, "y": 0.0, "z": action["z"]}
    if "x" in action:
        return {"x": 1.0, "y": 2.0 if kind == "A" else 0.0, "z": 3.0 if kind == "A" else 1.0}
    return {"x": 0.0 if kind == "A" else 1.0, "y": 2.0, "z": 2.0 if kind == "A" else 3.0}


ACTIONS = [{"z": 10.0}, {"y": 2.0}]
TRUSTED = graph("A")


def state() -> CandidateState:
    return CandidateState({"A": graph("A"), "B": graph("B"), "C": graph("C")}, trusted=TRUSTED)


def test_fixed_follows_frozen_order_and_counts_real_cost():
    result = run_identification(
        state(), observations("B"), ACTIONS, lambda action: environment("B", action),
        strategy="fixed", order=[0, 1],
    )
    assert result["action_history"] == [{"z": 10.0}, {"y": 2.0}]
    assert result["actions_used"] == 2
    assert result["real_cost"] == 2
    assert result["decision"]["status"] == "adopted"
    assert result["decision"]["candidate_id"] == "B"


def test_adaptive_skips_uninformative_action():
    result = run_identification(
        state(), observations("B"), ACTIONS, lambda action: environment("B", action),
        strategy="adaptive",
    )
    assert result["action_history"] == [{"y": 2.0}]
    assert result["actions_used"] == 1
    assert result["real_cost"] == 1
    assert result["decision"]["candidate_id"] == "B"


def test_budget_cap_causes_abstention_not_forced_choice():
    result = run_identification(
        state(), observations("B"), ACTIONS, lambda action: environment("B", action),
        strategy="adaptive", max_interventions=0,
    )
    assert result["actions_used"] == 0
    assert result["decision"]["status"] == "abstain"
    assert result["decision"]["graph"].to_json() == TRUSTED.to_json()


def test_observations_are_applied_before_any_action():
    result = run_identification(
        CandidateState({"A": graph("A"), "C": graph("C")}, trusted=TRUSTED),
        observations("A"), ACTIONS, lambda action: environment("A", action),
        strategy="adaptive",
    )
    assert result["post_observation_candidates"] == ("A", "C")
    assert result["actions_used"] == 0
    assert result["decision"]["status"] == "abstain"


def test_invalid_strategy_and_order_rejected():
    with pytest.raises(ValueError, match="strategy"):
        run_identification(state(), observations("B"), ACTIONS, lambda a: environment("B", a), strategy="bad")
    with pytest.raises(ValueError, match="order"):
        run_identification(state(), observations("B"), ACTIONS, lambda a: environment("B", a), strategy="fixed", order=[0, 0])
    with pytest.raises(ValueError, match="max_interventions"):
        run_identification(state(), observations("B"), ACTIONS, lambda a: environment("B", a), strategy="adaptive", max_interventions=-1)


def test_environment_values_must_be_complete_and_mapping():
    with pytest.raises(ValueError, match="结果节点集合"):
        run_identification(
            state(), observations("B"), [{"y": 2.0}],
            lambda action: {"y": 2.0}, strategy="adaptive",
        )
