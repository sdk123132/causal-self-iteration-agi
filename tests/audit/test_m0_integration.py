"""docs/0002 预注册的 M0 三阶梯事件链集成验收。纲领坐标：Q1/L0。"""

import pytest

from causal_rsi.audit import EventLog
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.reason import (
    CounterfactualTrace,
    InterventionTrace,
    PredictionTrace,
    counterfactual,
    intervene,
    predict,
    replay_counterfactual,
    replay_intervention,
    replay_prediction,
)


def node(nid: str, body, inputs: tuple[str, ...] = ()) -> Node:
    return Node(nid, "variable", inputs, body, {})


def apparatus() -> tuple[CausalIR, PredictionTrace, InterventionTrace, CounterfactualTrace, EventLog]:
    graph = CausalIR([
        node("product", Op("mul", (Var("sum"), Var("y"))), ("sum", "y")),
        node("y", Lit(3)),
        node("sum", Op("add", (Var("x"), Var("y"))), ("x", "y")),
        node("x", Lit(2)),
    ])
    prediction = predict(graph)
    intervention = intervene(graph, {"sum": 10})
    counterfactual_trace = counterfactual(graph, {"x": 2, "y": 3}, {"x": 10})
    log = EventLog()
    log.append("predict", prediction.to_dict())
    log.append("intervene", intervention.to_dict())
    log.append("counterfactual", counterfactual_trace.to_dict())
    return graph, prediction, intervention, counterfactual_trace, log


def assert_semantic_replay(
    graph: CausalIR,
    prediction: PredictionTrace,
    intervention: InterventionTrace,
    counterfactual_trace: CounterfactualTrace,
    restored: EventLog,
) -> None:
    events = restored.replay()
    assert [kind for kind, _ in events] == ["predict", "intervene", "counterfactual"]
    assert replay_prediction(graph, PredictionTrace.from_dict(events[0][1])).to_json() == prediction.to_json()
    assert replay_intervention(graph, InterventionTrace.from_dict(events[1][1])).to_json() == intervention.to_json()
    assert replay_counterfactual(graph, CounterfactualTrace.from_dict(events[2][1])).to_json() == counterfactual_trace.to_json()


def test_preregistered_three_rung_chain_replays_twice_without_drift() -> None:
    graph, prediction, intervention, counterfactual_trace, log = apparatus()

    assert prediction.values["product"] == 15
    assert intervention.values["product"] == 30
    assert intervention.intervened_graph.node("sum").inputs == ()
    assert counterfactual_trace.values["product"] == 39
    trusted_head = log.head_hash
    restored = EventLog.from_json(log.to_json(), expected_head_hash=trusted_head)
    assert_semantic_replay(graph, prediction, intervention, counterfactual_trace, restored)

    second_graph, second_prediction, second_intervention, second_counterfactual, second_log = apparatus()
    assert second_log.head_hash == trusted_head
    assert second_log.to_json() == log.to_json()
    assert_semantic_replay(
        second_graph,
        second_prediction,
        second_intervention,
        second_counterfactual,
        EventLog.from_json(second_log.to_json(), expected_head_hash=trusted_head),
    )


def test_preregistered_stale_hash_payload_tamper_is_rejected() -> None:
    *_, log = apparatus()
    forged = log.to_dict()
    forged["events"][0]["payload"]["steps"][-1]["value"] = 999

    with pytest.raises(ValueError, match="事件哈希不符"):
        EventLog.from_dict(forged)


def test_preregistered_tail_truncation_is_rejected_by_trusted_head() -> None:
    *_, log = apparatus()
    truncated = log.to_dict()
    truncated["events"].pop()

    with pytest.raises(ValueError, match="日志头哈希不符"):
        EventLog.from_dict(truncated, expected_head_hash=log.head_hash)


def test_rehashed_valid_chain_still_fails_semantic_prediction_replay() -> None:
    graph, _, _, _, log = apparatus()
    forged = log.to_dict()
    forged["events"][0]["payload"]["steps"][-1]["value"] = 999
    rehashed = EventLog()
    for event in forged["events"]:
        rehashed.append(event["kind"], event["payload"])

    assert rehashed.verify()
    forged_prediction = PredictionTrace.from_dict(rehashed.replay()[0][1])
    with pytest.raises(ValueError, match="重放漂移"):
        replay_prediction(graph, forged_prediction)
