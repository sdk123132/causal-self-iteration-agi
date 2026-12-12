"""docs/0016 的非仿射目标形状边界判别。纲领坐标：Q2/L2。"""

import re

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ValidationConfig,
    detect,
    propose,
    self_modify_once,
)
from causal_rsi.recursive import install_executable_propose_interface


OLD_ORDER = "counterexample_offset,affine_fit"
NEW_ORDER = "affine_fit,counterexample_offset"
REJECTION = "M1 最小 propose 目标必须为 x + 数值截距"


def non_affine_graph(order=OLD_ORDER):
    return install_executable_propose_interface(CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("mul", (Var("x"), Lit(3))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ]), order=order)


def non_affine_evidence():
    return (
        Evidence("h3", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c3", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def non_affine_probes():
    return {"p3": {"x": 3}}


def positive_graph():
    return install_executable_propose_interface(CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(1))), {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ]), order=OLD_ORDER)


def positive_evidence():
    return (
        Evidence("h1", "history", {"x": 0}, {"y": 1, "z": 2}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def positive_probes():
    return {"p_minus": {"x": -1}, "p_plus": {"x": 3}}


def test_non_affine_shape_is_rejected_before_candidates_on_both_rule_orders():
    old = non_affine_graph(OLD_ORDER)
    new = non_affine_graph(NEW_ORDER)
    diff = old.diff(new)
    assert not diff["added"] and not diff["removed"]
    assert [item["nid"] for item in diff["changed"]] == ["propose"]

    for current in (old, new):
        gaps = detect(current, non_affine_evidence())
        assert len(gaps) == 1
        assert gaps[0].evidence_id == "c3"
        assert gaps[0].target == "y"
        assert gaps[0].actual == {"y": 6, "z": 12}
        assert gaps[0].expected == {"y": 5, "z": 10}

        before_json = current.to_json()
        before_hash = current.content_hash()
        with pytest.raises(ValueError, match=re.escape(REJECTION)):
            propose(current, gaps, non_affine_evidence())
        assert current.to_json() == before_json
        assert current.content_hash() == before_hash


def test_non_affine_shape_does_not_apply_and_positive_control_remains_bound():
    # 0042 §2 S3 同类更新（第 7 处，预注册清单枚举遗漏，0043 §0 披露）：
    # propose 失败按显式状态返回 trace；图零变化断言原样保留。
    for rule_flag in (True, False):
        current = non_affine_graph()
        before_json = current.to_json()
        before_hash = current.content_hash()
        trace = self_modify_once(
            current,
            non_affine_evidence(),
            non_affine_probes(),
            enabled=True,
            allow_rule_modification=rule_flag,
            validation_config=ValidationConfig(),
        )
        assert trace.status == "propose_failed"
        assert trace.candidates == () and trace.validations == ()
        assert trace.final_graph == trace.original_graph
        failed_event = trace.event_log.events[-1]
        assert failed_event.kind == "propose_failed"
        assert failed_event.payload["error"] == REJECTION
        assert [event.kind for event in trace.event_log.events] == [
            "detect", "propose_failed"
        ]
        assert current.to_json() == before_json
        assert current.content_hash() == before_hash

    original = positive_graph()
    control = self_modify_once(
        original,
        positive_evidence(),
        positive_probes(),
        enabled=True,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
    )
    assert control.status == "applied"
    assert [item.candidate_id for item in control.candidates] == [
        "counterexample_offset", "affine_fit", "prefer_first_valid_affine_fit"
    ]
    assert [item.passed for item in control.validations] == [False, True, True]
    assert control.final_graph.diff(original)["changed"][0]["nid"] == "propose"
    assert control.final_graph.node("y") == original.node("y")
