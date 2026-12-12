"""M0-3 小型 SCM predict 与可重放轨迹契约。纲领坐标：Q1/L0。"""

import pytest

from causal_rsi.ir import CausalIR, If, Lit, Node, Op, Var
from causal_rsi.reason import PredictionStep, PredictionTrace, predict, replay_prediction


def node(nid: str, body, inputs: tuple[str, ...] = ()) -> Node:
    return Node(nid, "variable", inputs, body, {})


def scm() -> CausalIR:
    return CausalIR([
        node("product", Op("mul", (Var("sum"), Var("y"))), ("sum", "y")),
        node("y", Lit(3)),
        node("sum", Op("add", (Var("x"), Var("y"))), ("x", "y")),
        node("x", Lit(2)),
    ])


def test_small_scm_forward_prediction_is_topological_and_deterministic() -> None:
    trace = predict(scm())

    assert trace.values == {"x": 2, "y": 3, "sum": 5, "product": 15}
    assert [step.nid for step in trace.steps] == list(scm().topological_order)
    assert [step.source for step in trace.steps] == ["computed"] * 4
    assert trace.graph_hash == scm().content_hash()
    assert predict(scm()).to_json() == trace.to_json()


def test_observations_override_values_for_downstream_forward_prediction() -> None:
    trace = predict(scm(), {"sum": 10})

    assert trace.values == {"x": 2, "y": 3, "sum": 10, "product": 30}
    assert [step.source for step in trace.steps] == [
        "computed",
        "computed",
        "observed",
        "computed",
    ]
    assert replay_prediction(scm(), trace).to_json() == trace.to_json()


def test_input_node_and_observation_order_do_not_change_trace() -> None:
    left = predict(scm(), {"y": 4, "x": 1})
    nodes = list(reversed(scm().nodes))
    right = predict(CausalIR(nodes), {"x": 1, "y": 4})

    assert left.values == {"x": 1, "y": 4, "sum": 5, "product": 20}
    assert right.to_json() == left.to_json()


def test_if_evaluates_only_the_selected_branch() -> None:
    graph = CausalIR([
        node("a", If(Lit(True), Lit(7), Op("div", (Lit(1), Lit(0))))),
        node("b", If(Lit(False), Op("div", (Lit(1), Lit(0))), Lit(9))),
    ])

    assert predict(graph).values == {"a": 7, "b": 9}


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (Op("add", (Lit(6), Lit(3))), 9),
        (Op("sub", (Lit(6), Lit(3))), 3),
        (Op("mul", (Lit(6), Lit(3))), 18),
        (Op("div", (Lit(6), Lit(3))), 2.0),
        (Op("neg", (Lit(6),)), -6),
        (Op("eq", (Lit(1), Lit(True))), False),
        (Op("ne", (Lit(1), Lit(True))), True),
        (Op("lt", (Lit(3), Lit(6))), True),
        (Op("le", (Lit(3), Lit(3))), True),
        (Op("gt", (Lit(6), Lit(3))), True),
        (Op("ge", (Lit(3), Lit(3))), True),
        (Op("and", (Lit(True), Lit(False))), False),
        (Op("or", (Lit(True), Lit(False))), True),
        (Op("not", (Lit(False),)), True),
    ],
)
def test_every_whitelisted_operator_has_deterministic_semantics(expression, expected) -> None:
    assert predict(CausalIR([node("a", expression)])).values["a"] == expected


@pytest.mark.parametrize(
    "body",
    [
        Op("add", (Lit(True), Lit(1))),
        Op("and", (Lit(True), Lit(1))),
        Op("neg", (Lit("x"),)),
        Op("lt", (Lit("a"), Lit("b"))),
        Op("div", (Lit(1), Lit(0))),
        Op("mul", (Lit(1e308), Lit(2.0))),
        If(Lit(1), Lit(1), Lit(2)),
    ],
)
def test_invalid_runtime_values_fail_at_the_current_node(body) -> None:
    with pytest.raises(ValueError, match="节点 'a' 求值失败"):
        predict(CausalIR([node("a", body)]))


def test_rule_nodes_and_invalid_observations_are_rejected() -> None:
    rule_graph = CausalIR([Node("r", "rule", (), Lit(1), {})])
    with pytest.raises(ValueError, match="仅支持 variable 节点"):
        predict(rule_graph)
    with pytest.raises(KeyError, match="未知观测节点"):
        predict(scm(), {"missing": 1})
    with pytest.raises(TypeError, match="observations 必须是 Mapping"):
        predict(scm(), [("x", 1)])
    with pytest.raises(TypeError, match="观测值"):
        predict(scm(), {"x": [1]})


def test_trace_dict_json_roundtrip_and_defensive_accessors() -> None:
    trace = predict(scm(), {"x": 4})

    assert PredictionTrace.from_dict(trace.to_dict()).to_json() == trace.to_json()
    assert PredictionTrace.from_json(trace.to_json()).to_json() == trace.to_json()
    values = trace.values
    observations = trace.observations
    exported = trace.to_dict()
    values["x"] = 99
    observations["x"] = 99
    exported["steps"][0]["value"] = 99
    exported["observations"]["x"] = 99

    assert trace.values["x"] == 4
    assert trace.observations == {"x": 4}
    assert trace.steps[0].value == 4


def test_replay_rejects_graph_observation_and_step_drift() -> None:
    trace = predict(scm(), {"x": 4})

    changed_graph = CausalIR([
        node("x", Lit(3)),
        node("y", Lit(3)),
        node("sum", Op("add", (Var("x"), Var("y"))), ("x", "y")),
        node("product", Op("mul", (Var("sum"), Var("y"))), ("sum", "y")),
    ])
    with pytest.raises(ValueError, match="图内容哈希不符"):
        replay_prediction(changed_graph, trace)

    changed_observation = trace.to_dict()
    changed_observation["observations"]["x"] = 5
    with pytest.raises(ValueError, match="重放漂移"):
        replay_prediction(scm(), PredictionTrace.from_dict(changed_observation))

    changed_step = trace.to_dict()
    changed_step["steps"][-1]["value"] = 999
    with pytest.raises(ValueError, match="重放漂移"):
        replay_prediction(scm(), PredictionTrace.from_dict(changed_step))


def test_replay_comparison_is_json_scalar_type_sensitive() -> None:
    graph = CausalIR([node("a", Lit(0))])
    trace = predict(graph, {"a": True})
    forged = trace.to_dict()
    forged["steps"][0]["value"] = 1

    with pytest.raises(ValueError, match="重放漂移"):
        replay_prediction(graph, PredictionTrace.from_dict(forged))


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        ([], TypeError, "必须是 dict"),
        ({}, ValueError, "字段不符"),
        ({"graph_hash": "0" * 64, "observations": [], "steps": []}, TypeError, "observations"),
        ({"graph_hash": "bad", "observations": {}, "steps": []}, ValueError, "graph_hash"),
        (
            {"graph_hash": "0" * 64, "observations": {}, "steps": [0]},
            TypeError,
            "轨迹步骤",
        ),
    ],
)
def test_trace_deserialization_rejects_malformed_schema(value, error, match) -> None:
    with pytest.raises(error, match=match):
        PredictionTrace.from_dict(value)


def test_trace_json_rejects_duplicate_keys_and_replay_requires_trace() -> None:
    with pytest.raises(ValueError, match="重复键: 'steps'"):
        PredictionTrace.from_json(
            f'{{"graph_hash":"{"0" * 64}","observations":{{}},"steps":[],"steps":[]}}'
        )
    with pytest.raises(TypeError, match="仅接受 PredictionTrace"):
        replay_prediction(scm(), {})


def test_prediction_step_rejects_string_subclass_source() -> None:
    class StringSubclass(str):
        pass

    with pytest.raises(TypeError, match="source 必须是字符串"):
        PredictionStep("a", StringSubclass("observed"), 1)
    with pytest.raises(TypeError, match="source 必须是字符串"):
        PredictionStep("a", ["observed"], 1)
