"""M0-3 小型 SCM do 干预与可重放轨迹契约。纲领坐标：Q1/L0。"""

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.reason import InterventionTrace, intervene, predict, replay_intervention


def node(nid: str, body, inputs: tuple[str, ...] = ()) -> Node:
    return Node(nid, "variable", inputs, body, {})


def scm() -> CausalIR:
    return CausalIR([
        node("product", Op("mul", (Var("sum"), Var("y"))), ("sum", "y")),
        node("y", Lit(3)),
        node("sum", Op("add", (Var("x"), Var("y"))), ("x", "y")),
        node("x", Lit(2)),
    ])


def test_do_cuts_target_inputs_and_preserves_original_graph() -> None:
    original = scm()
    original_json = original.to_json()

    trace = intervene(original, {"sum": 10})

    assert trace.values == {"x": 2, "y": 3, "sum": 10, "product": 30}
    assert original.to_json() == original_json
    assert original.node("sum").inputs == ("x", "y")
    assert trace.intervened_graph.node("sum").inputs == ()
    assert trace.intervened_graph.node("sum").body == Lit(10)
    assert trace.intervened_graph.topological_order == ("sum", "x", "y", "product")
    assert trace.graph_hash == original.content_hash()
    assert trace.prediction.graph_hash == trace.intervened_graph.content_hash()
    assert replay_intervention(original, trace).to_json() == trace.to_json()


def test_do_has_explicit_cut_graph_unlike_observational_prediction() -> None:
    observed = predict(scm(), {"sum": 10})
    intervened = intervene(scm(), {"sum": 10})

    assert observed.values == intervened.values
    assert observed.graph_hash == scm().content_hash()
    assert intervened.intervened_graph.content_hash() != scm().content_hash()


def test_multiple_actions_and_input_order_are_deterministic() -> None:
    left = intervene(scm(), {"product": 100, "x": 4})
    right_graph = CausalIR(reversed(scm().nodes))
    right = intervene(right_graph, {"x": 4, "product": 100})

    assert left.values == {"x": 4, "y": 3, "sum": 7, "product": 100}
    assert left.to_json() == right.to_json()
    assert left.intervened_graph.node("x").body == Lit(4)
    assert left.intervened_graph.node("product").inputs == ()


def test_intervention_trace_roundtrip_and_defensive_accessors() -> None:
    trace = intervene(scm(), {"x": 4})

    assert InterventionTrace.from_dict(trace.to_dict()).to_json() == trace.to_json()
    assert InterventionTrace.from_json(trace.to_json()).to_json() == trace.to_json()
    actions = trace.actions
    graph = trace.intervened_graph
    exported = trace.to_dict()
    actions["x"] = 99
    graph._index["x"].body = Lit(99)
    exported["actions"]["x"] = 99
    exported["intervened_graph"]["nodes"][0]["body"]["value"] = 99

    assert trace.actions == {"x": 4}
    assert trace.intervened_graph.node("x").body == Lit(4)
    assert trace.values["sum"] == 7


def test_replay_rejects_cross_graph_and_action_drift() -> None:
    trace = intervene(scm(), {"x": 4})
    changed_graph = CausalIR([
        node("x", Lit(3)),
        node("y", Lit(3)),
        node("sum", Op("add", (Var("x"), Var("y"))), ("x", "y")),
        node("product", Op("mul", (Var("sum"), Var("y"))), ("sum", "y")),
    ])
    with pytest.raises(ValueError, match="原图内容哈希不符"):
        replay_intervention(changed_graph, trace)

    changed_action = trace.to_dict()
    changed_action["actions"]["x"] = 5
    with pytest.raises(ValueError, match="干预重放漂移"):
        replay_intervention(scm(), InterventionTrace.from_dict(changed_action))


def test_replay_rejects_prediction_step_drift() -> None:
    trace = intervene(scm(), {"x": 4})
    forged = trace.to_dict()
    forged["prediction"]["steps"][-1]["value"] = 999

    with pytest.raises(ValueError, match="干预重放漂移"):
        replay_intervention(scm(), InterventionTrace.from_dict(forged))


def test_trace_constructor_binds_prediction_to_intervened_graph() -> None:
    trace = intervene(scm(), {"x": 4})
    forged = trace.to_dict()
    forged["intervened_graph"] = scm().to_dict()

    with pytest.raises(ValueError, match="预测轨迹与干预图哈希不符"):
        InterventionTrace.from_dict(forged)


def test_empty_unknown_and_invalid_actions_are_rejected_atomically() -> None:
    original_json = scm().to_json()
    with pytest.raises(ValueError, match="至少一个 do 干预"):
        intervene(scm(), {})
    with pytest.raises(KeyError, match="未知干预节点"):
        intervene(scm(), {"missing": 1})
    with pytest.raises(TypeError, match="actions 必须是 Mapping"):
        intervene(scm(), [("x", 1)])
    with pytest.raises(TypeError, match="干预值"):
        intervene(scm(), {"x": [1]})
    assert scm().to_json() == original_json


def test_rule_nodes_remain_invalid_under_do() -> None:
    graph = CausalIR([Node("r", "rule", (), Lit(1), {})])
    with pytest.raises(ValueError, match="仅支持 variable 节点"):
        intervene(graph, {"r": 2})


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        ([], TypeError, "必须是 dict"),
        ({}, ValueError, "字段不符"),
        (
            {"graph_hash": "bad", "actions": {}, "intervened_graph": {"nodes": []}, "prediction": {}},
            ValueError,
            "graph_hash",
        ),
    ],
)
def test_intervention_trace_rejects_malformed_schema(value, error, match) -> None:
    with pytest.raises(error, match=match):
        InterventionTrace.from_dict(value)


def test_intervention_json_rejects_duplicate_keys_and_replay_requires_trace() -> None:
    with pytest.raises(ValueError, match="重复键: 'actions'"):
        InterventionTrace.from_json(
            f'{{"graph_hash":"{"0" * 64}","actions":{{}},"actions":{{}}}}'
        )
    with pytest.raises(TypeError, match="仅接受 InterventionTrace"):
        replay_intervention(scm(), {})
