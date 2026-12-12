"""docs/0042 的 propose 失败 trace 传播契约：显式状态 propose_failed、主/replay 同步、既有正向零漂移。纲领坐标：Q2/L2。"""

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
)
from causal_rsi.recursive import install_executable_propose_interface


SHAPE_REJECTION = "M1 最小 propose 目标必须为 x + 数值截距或 x * 数值系数"
OLD = "counterexample_offset,affine_fit"
NEW = "affine_fit,counterexample_offset"
INTERCEPT_BODY = Op("add", (Var("x"), Lit(2)))
AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
UNIT_BODY = Op("add", (Var("x"), Lit(2)))
E7_AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(4))), Lit(-1)))


def variable_graph(body):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def evidence():
    return (
        Evidence("h4", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c4", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
        Evidence("c5", "counterexample", {"x": 4}, {"y": 6, "z": 12}),
    )


def probes():
    return {"p5": {"x": 5}}


def g3_prime(order=NEW):
    # 0030 T3 同装置：affine 产物形状 + NEW 顺序 + v3 旗标。
    return install_executable_propose_interface(
        variable_graph(AFFINE_BODY),
        order=order,
        allow_multiplicative_target=True,
    )


def run(current, ev=None, pr=None, rule=True):
    return self_modify_once(
        current,
        evidence() if ev is None else ev,
        probes() if pr is None else pr,
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=rule,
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
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash,
    )


def test_t1_main_loop_propose_failed_contract():
    # S1（0042 §2）：G3' 上闭环返回显式失败 trace，不再穿透异常。
    current = g3_prime()
    original_json = current.to_json()
    original_hash = current.content_hash()

    trace = run(current)

    assert trace.status == "propose_failed"
    assert len(trace.gaps) == 1
    gap = trace.gaps[0]
    assert gap.evidence_id == "c5" and gap.target == "y"
    assert gap.actual == {"y": 9, "z": 18}
    assert gap.expected == {"y": 6, "z": 12}
    assert trace.candidates == ()
    assert trace.validations == ()
    assert trace.applied_graph is None
    assert trace.final_graph == trace.original_graph
    assert trace.final_graph.to_json() == original_json
    assert trace.final_graph.content_hash() == original_hash
    # 输入图零就地修改。
    assert current.to_json() == original_json
    assert current.content_hash() == original_hash
    # 事件契约。
    kinds = [event.kind for event in trace.event_log.events]
    assert kinds == ["detect", "propose_failed"]
    failed_event = trace.event_log.events[-1]
    assert failed_event.payload["error"] == SHAPE_REJECTION
    assert failed_event.payload["original_hash"] == original_hash
    # 严格 JSON 往返。
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )
    assert restored.to_json() == trace.to_json()
    # 二次构造零漂移。
    second = run(g3_prime())
    assert second.to_json() == trace.to_json()
    assert second.event_log.head_hash == trace.event_log.head_hash


def test_t2_replay_sync_v1_path_and_positive_zero_drift():
    # S2a：独立受信 replay 重建与主循环逐字节一致。
    current = g3_prime()
    trace = run(current)
    replayed = replay(trace, g3_prime())
    assert replayed.to_json() == trace.to_json()
    assert replayed.event_log.head_hash == trace.event_log.head_hash

    # S2b：v1 路径（allow_rule_modification=False）共用 loop 捕获，同构读数。
    v1_trace = self_modify_once(
        g3_prime(), evidence(), probes(),
        enabled=True, rollback_after_apply=False,
        allow_rule_modification=False,
        validation_config=ValidationConfig(),
    )
    assert v1_trace.status == "propose_failed"
    v1_kinds = [event.kind for event in v1_trace.event_log.events]
    assert v1_kinds == ["detect", "propose_failed"]
    assert v1_trace.final_graph == v1_trace.original_graph

    # S2c：既有正向零漂移抽检——v6 E7 收敛（0040 S1）。
    e7 = (
        Evidence("h7", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c7", "counterexample", {"x": 2}, {"y": 7, "z": 14}),
    )
    p7 = {"p7": {"x": 3}}
    v6_converge = install_executable_propose_interface(
        variable_graph(UNIT_BODY),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )
    r1 = run(v6_converge, ev=e7, pr=p7)
    assert r1.status == "applied"
    assert r1.final_graph.node("y").body == E7_AFFINE_BODY
    r2 = run(CausalIR.from_json(r1.final_graph.to_json()), ev=e7, pr=p7)
    assert r2.status == "no_gap"

    # S2d：既有正向零漂移抽检——v6 E3 阻断（0040 S2）。
    v6_block = install_executable_propose_interface(
        variable_graph(INTERCEPT_BODY),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )
    blocked = run(v6_block)
    assert blocked.status == "no_valid_candidate"
    blocked_kinds = [event.kind for event in blocked.event_log.events]
    assert blocked_kinds == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
