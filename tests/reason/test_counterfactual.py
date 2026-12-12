"""M0-3 受限确定性反事实与重放契约。纲领坐标：Q1/L0。"""

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.reason import CounterfactualTrace, counterfactual, replay_counterfactual


def node(nid: str, body, inputs: tuple[str, ...] = ()) -> Node:
    return Node(nid, "variable", inputs, body, {})


def scm() -> CausalIR:
    return CausalIR([
        node("product", Op("mul", (Var("sum"), Var("y"))), ("sum", "y")),
        node("y", Lit(3)),
        node("sum", Op("add", (Var("x"), Var("y"))), ("x", "y")),
        node("x", Lit(2)),
    ])


def test_abduction_action_prediction_uses_factual_roots() -> None:
    original = scm()
    original_json = original.to_json()

    trace = counterfactual(original, {"x": 2, "y": 3}, {"x": 10})

    assert trace.abduction == {"x": 2, "y": 3}
    assert trace.factual_prediction.values["product"] == 15
    assert trace.values == {"x": 10, "y": 3, "sum": 13, "product": 39}
    assert trace.actions == {"x": 10}
    assert trace.graph_hash == original.content_hash()
    assert trace.intervention.graph_hash == original.content_hash()
    assert original.to_json() == original_json
    assert replay_counterfactual(original, trace).to_json() == trace.to_json()


def test_internal_factual_observation_is_checked_not_carried_as_noise() -> None:
    trace = counterfactual(scm(), {"x": 2, "y": 3, "sum": 5}, {"sum": 10})

    assert trace.factual["sum"] == 5
    assert trace.abduction == {"x": 2, "y": 3}
    assert trace.factual_prediction.observations == {"x": 2, "y": 3}
    assert trace.values["product"] == 30


def test_missing_exogenous_root_is_rejected_instead_of_fake_inverse_abduction() -> None:
    with pytest.raises(ValueError, match="缺少外生根观测.*'y'"):
        counterfactual(scm(), {"x": 2}, {"x": 10})
    with pytest.raises(ValueError, match="缺少外生根观测"):
        counterfactual(scm(), {"sum": 5}, {"x": 10})


@pytest.mark.parametrize("observed", [6, True])
def test_conflicting_or_type_changed_internal_fact_is_rejected(observed) -> None:
    with pytest.raises(ValueError, match="事实观测与结构方程不一致.*'sum'"):
        counterfactual(scm(), {"x": 2, "y": 3, "sum": observed}, {"x": 10})


def test_counterfactual_trace_roundtrip_and_order_are_deterministic() -> None:
    left = counterfactual(scm(), {"y": 4, "x": 1}, {"product": 100, "x": 5})
    right = counterfactual(
        CausalIR(reversed(scm().nodes)),
        {"x": 1, "y": 4},
        {"x": 5, "product": 100},
    )

    assert left.values == {"x": 5, "y": 4, "sum": 9, "product": 100}
    assert left.intervention.graph_hash != scm().content_hash()
    assert left.to_json() == right.to_json()
    assert CounterfactualTrace.from_dict(left.to_dict()).to_json() == left.to_json()
    assert CounterfactualTrace.from_json(left.to_json()).to_json() == left.to_json()


def test_counterfactual_accessors_and_exports_are_defensive() -> None:
    trace = counterfactual(scm(), {"x": 2, "y": 3}, {"x": 10})
    factual = trace.factual
    abduction = trace.abduction
    exported = trace.to_dict()
    factual["x"] = 99
    abduction["x"] = 99
    exported["factual"]["x"] = 99
    exported["abduction"]["x"] = 99

    assert trace.factual == {"x": 2, "y": 3}
    assert trace.abduction == {"x": 2, "y": 3}
    assert trace.values["product"] == 39


def test_replay_rejects_cross_graph_factual_abduction_and_prediction_drift() -> None:
    trace = counterfactual(scm(), {"x": 2, "y": 3}, {"x": 10})
    changed_graph = CausalIR([
        node("x", Lit(3)),
        node("y", Lit(3)),
        node("sum", Op("add", (Var("x"), Var("y"))), ("x", "y")),
        node("product", Op("mul", (Var("sum"), Var("y"))), ("sum", "y")),
    ])
    with pytest.raises(ValueError, match="原图内容哈希不符"):
        replay_counterfactual(changed_graph, trace)

    changed_factual = trace.to_dict()
    changed_factual["factual"]["x"] = 4
    changed_factual["abduction"]["x"] = 4
    with pytest.raises(ValueError, match="反事实重放漂移"):
        replay_counterfactual(scm(), CounterfactualTrace.from_dict(changed_factual))

    changed_prediction = trace.to_dict()
    changed_prediction["intervention"]["prediction"]["steps"][-1]["value"] = 999
    with pytest.raises(ValueError, match="反事实重放漂移"):
        replay_counterfactual(scm(), CounterfactualTrace.from_dict(changed_prediction))


def test_trace_constructor_binds_factual_prediction_and_abduction() -> None:
    trace = counterfactual(scm(), {"x": 2, "y": 3}, {"x": 10})
    forged = trace.to_dict()
    forged["abduction"]["x"] = 99

    with pytest.raises(ValueError, match="abduction 必须来自 factual"):
        CounterfactualTrace.from_dict(forged)


def test_unknown_facts_actions_and_empty_actions_are_rejected() -> None:
    with pytest.raises(KeyError, match="未知事实观测节点"):
        counterfactual(scm(), {"x": 2, "y": 3, "missing": 0}, {"x": 10})
    with pytest.raises(KeyError, match="未知干预节点"):
        counterfactual(scm(), {"x": 2, "y": 3}, {"missing": 0})
    with pytest.raises(ValueError, match="至少一个 do 干预"):
        counterfactual(scm(), {"x": 2, "y": 3}, {})
    with pytest.raises(TypeError, match="事实值"):
        counterfactual(scm(), {"x": [2], "y": 3}, {"x": 10})


def test_rule_nodes_are_rejected_before_counterfactual_claims() -> None:
    graph = CausalIR([Node("r", "rule", (), Lit(1), {})])
    with pytest.raises(ValueError, match="仅支持 variable 节点"):
        counterfactual(graph, {"r": 1}, {"r": 2})


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        ([], TypeError, "必须是 dict"),
        ({}, ValueError, "字段不符"),
        (
            {"graph_hash": "bad", "factual": {}, "abduction": {}, "factual_prediction": {}, "intervention": {}},
            ValueError,
            "graph_hash",
        ),
    ],
)
def test_counterfactual_trace_rejects_malformed_schema(value, error, match) -> None:
    with pytest.raises(error, match=match):
        CounterfactualTrace.from_dict(value)


def test_counterfactual_json_rejects_duplicate_keys_and_replay_requires_trace() -> None:
    with pytest.raises(ValueError, match="重复键: 'factual'"):
        CounterfactualTrace.from_json(
            f'{{"graph_hash":"{"0" * 64}","factual":{{}},"factual":{{}}}}'
        )
    with pytest.raises(TypeError, match="仅接受 CounterfactualTrace"):
        replay_counterfactual(scm(), {})
