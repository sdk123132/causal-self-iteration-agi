"""docs/0029 的顺序证据流下第二层递归边界与已覆盖反例回归边界判别。纲领坐标：Q2/L2。"""

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    Evidence,
    ModificationTrace,
    ValidationConfig,
    detect,
    propose,
    replay_modification,
    self_modify_once,
    validate,
    variable_projection,
)
from causal_rsi.modify.apply import apply_candidate
from causal_rsi.modify.patch import materialize_candidate
from causal_rsi.reason import predict
from causal_rsi.recursive import install_executable_propose_interface

OLD = "counterexample_offset,affine_fit"
NEW = "affine_fit,counterexample_offset"
NEW_REJECTION = "M1 最小 propose 目标必须为 x + 数值截距或 x * 数值系数"
INTERCEPT_BODY = Op("add", (Var("x"), Lit(2)))
AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
OFFSET_BODY = Op("add", (Var("x"), Lit(3)))


def variable_graph(body):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def graph(body, order):
    return install_executable_propose_interface(
        variable_graph(body),
        order=order,
        allow_multiplicative_target=True,
    )


def g1():
    return graph(INTERCEPT_BODY, OLD)


def g2():
    return graph(INTERCEPT_BODY, NEW)


def g3():
    return graph(AFFINE_BODY, NEW)


def evidence():
    return (
        Evidence("h4", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c4", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
        Evidence("c5", "counterexample", {"x": 4}, {"y": 6, "z": 12}),
    )


def probes():
    return {"p5": {"x": 5}}


def run(current):
    return self_modify_once(
        current,
        evidence(),
        probes(),
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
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


def test_rule_depth_bounded_and_new_order_structurally_locked():
    # 0887 P-2 更新（0885 §3.2 #5）：e3 的 c5（x=4 期望 6/12）在 y=x+2 上已被
    # 当前图覆盖，affine_fit（9/18）与 counterexample_offset（7/14）均使该已覆盖
    # 反例回归，收紧后两候选同死于 covered_counterexample_regressed。
    # T1 的 rule 修改链因 first_valid=None 不再产生；T1/T2 均进入吸收态。
    # 原「恰一次 rule 修改 / 恰一次 apply」读数由同文件 reverse 对照与
    # test_g2_monotonic_coverage.py 的 h1c1 认可路径承担，保护意图不弱化。
    # T1（G1：y=x+2，OLD 顺序）：候选池变空，吸收态，propose 序保持 OLD。
    original = g1()
    original_json = original.to_json()
    original_hash = original.content_hash()
    t1 = run(original)
    assert t1.status == "no_valid_candidate"
    assert t1.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
    assert len(t1.gaps) == 1
    assert t1.gaps[0].evidence_id == "c4" and t1.gaps[0].target == "y"
    assert t1.gaps[0].actual == {"y": 4, "z": 8}
    assert t1.gaps[0].expected == {"y": 5, "z": 10}
    by_id = {item.candidate_id: item for item in t1.candidates}
    assert [item.candidate_id for item in t1.candidates] == [
        "counterexample_offset", "affine_fit"
    ]
    assert by_id["counterexample_offset"].body == OFFSET_BODY
    assert by_id["affine_fit"].body == AFFINE_BODY
    assert [report.passed for report in t1.validations] == [False, False]
    assert [report.gates[1].reason for report in t1.validations] == [
        "covered_counterexample_regressed", "covered_counterexample_regressed"
    ]
    # first_valid=None：无 rule 候选、无 propose_rule/apply 事件。
    assert all(item.target != "propose" for item in t1.candidates)
    assert "propose_rule" not in [event.kind for event in t1.event_log.events]
    assert [event.kind for event in t1.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
    assert sum(event.kind == "apply" for event in t1.event_log.events) == 0
    diff = t1.final_graph.diff(original)
    assert not diff["added"] and not diff["removed"] and not diff["changed"]
    assert t1.final_graph.to_json() == original_json
    assert t1.final_graph.content_hash() == original_hash
    assert t1.final_graph.node("propose").body == Lit(OLD)
    assert t1.final_graph.node("y").body == INTERCEPT_BODY
    assert t1.final_graph.node("y") == original.node("y")
    assert original.node("propose").body == Lit(OLD)
    assert original.to_json() == original_json
    assert original.content_hash() == original_hash
    t1_second = run(g1())
    assert t1_second.to_json() == t1.to_json()
    assert t1_second.event_log.head_hash == t1.event_log.head_hash
    assert replay(t1, g1()).to_json() == t1.to_json()

    # T2（G2：y=x+2，NEW 顺序）：同证据同起点，候选池同样变空，吸收态。
    trusted = g2()
    trusted_json = trusted.to_json()
    trusted_hash = trusted.content_hash()
    t2 = run(trusted)
    assert t2.status == "no_valid_candidate"
    assert t2.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
    assert len(t2.gaps) == 1
    assert t2.gaps[0].evidence_id == "c4" and t2.gaps[0].target == "y"
    assert t2.gaps[0].actual == {"y": 4, "z": 8}
    assert t2.gaps[0].expected == {"y": 5, "z": 10}
    assert [item.candidate_id for item in t2.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    assert [report.passed for report in t2.validations] == [False, False]
    assert [report.gates[1].reason for report in t2.validations] == [
        "covered_counterexample_regressed", "covered_counterexample_regressed"
    ]
    assert all(item.target != "propose" for item in t2.candidates)
    assert [event.kind for event in t2.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
    assert "propose_rule" not in [event.kind for event in t2.event_log.events]
    assert sum(event.kind == "apply" for event in t2.event_log.events) == 0
    diff = t2.final_graph.diff(trusted)
    assert not diff["added"] and not diff["removed"] and not diff["changed"]
    assert t2.final_graph.to_json() == trusted_json
    assert t2.final_graph.content_hash() == trusted_hash
    assert t2.final_graph.node("y").body == INTERCEPT_BODY
    assert t2.final_graph.node("propose").body == Lit(NEW)
    assert t2.original_graph.node("propose").body == Lit(NEW)
    assert trusted.to_json() == trusted_json
    assert trusted.content_hash() == trusted_hash
    t2_second = run(g2())
    assert t2_second.to_json() == t2.to_json()
    assert t2_second.event_log.head_hash == t2.event_log.head_hash
    assert replay(t2, g2()).to_json() == t2.to_json()

    # 手工 reverse 对照（G3 上，0029 §2 T3 末段）：四关 [True, False, False, True]。
    current = g3()
    current_json = current.to_json()
    current_hash = current.content_hash()
    reverse = CandidatePatch("reverse_control", "propose", Lit(OLD))
    report = validate(current, reverse, evidence(), probes(), ValidationConfig())
    assert [gate.passed for gate in report.gates] == [True, False, False, True]
    assert report.gates[1].reason == "rule_behavior_failed"
    assert report.gates[2].reason == "rule_behavior_failed"
    with pytest.raises(ValueError, match="重算四关未全过"):
        apply_candidate(current, report, evidence(), probes(), ValidationConfig())
    assert current.to_json() == current_json
    assert current.content_hash() == current_hash


def test_covered_counterexample_regression_and_affine_product_boundary():
    # 0887 P-2 更新（0885 §3.2 #6）：T2 不再 apply，final 保持 y=x+2，
    # 故 detect 报的是 c4（4/8）而非原 c5（9/18）。原「已覆盖反例回归无门控
    # 拦截」的三处见证（x+3、affine、c4_regress）在收紧后均被拦截，
    # 改为显式拒绝断言＋纯 predict 读数保留回归事实见证。
    t2 = run(g2())
    assert t2.status == "no_valid_candidate"
    gaps = detect(t2.final_graph, evidence())
    assert len(gaps) == 1
    assert gaps[0].evidence_id == "c4" and gaps[0].target == "y"
    assert gaps[0].actual == {"y": 4, "z": 8}
    assert gaps[0].expected == {"y": 5, "z": 10}

    # 手工对照下限（G1 上）：破坏 history 的候选被拒绝（0029 §3.2.2）。
    # 0029 示例 x+9 实际被更早的反例覆盖检查拒绝（执行期发现，见 0030）。
    current = g1()
    breaks = CandidatePatch("breaks_history", "y", Op("add", (Var("x"), Lit(9))))
    breaks_report = validate(
        current, breaks, evidence(), probes(), ValidationConfig()
    )
    assert breaks_report.passed is False
    assert breaks_report.gates[1].reason == "counterexample_not_explained"
    # x+3 在 e3 上的死因更新：c5 已覆盖（6/12），x+3@4=7/14 回归，
    # 收紧后先死于反例精确一致关，原 history 关被更早检查遮蔽。
    offset = CandidatePatch("history_regress_control", "y", OFFSET_BODY)
    offset_report = validate(
        current, offset, evidence(), probes(), ValidationConfig()
    )
    assert offset_report.passed is False
    assert offset_report.gates[1].reason == "covered_counterexample_regressed"
    # history 回归关见证意图保留：无已覆盖反例的 h1/c1 上 x+3 仍死于 history 关。
    h1c1 = (
        Evidence("h1", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )
    offset_h1c1_report = validate(
        g1(), offset, h1c1, probes(), ValidationConfig()
    )
    assert offset_h1c1_report.passed is False
    assert offset_h1c1_report.gates[1].reason == "history_coverage_regressed"

    # 合法斜率候选 (x*2)+1（即 T1/T2 的 affine_fit）使已覆盖反例 c5
    # （x=4 期望 6/12）回归为 9/18；收紧后该回归被门控拦截（原为四关全过）。
    affine = CandidatePatch("affine_fit", "y", AFFINE_BODY)
    affine_report = validate(
        current, affine, evidence(), probes(), ValidationConfig()
    )
    assert affine_report.passed is False
    assert affine_report.gates[1].reason == "covered_counterexample_regressed"
    affine_graph = materialize_candidate(current, affine)
    assert predict(variable_projection(current), {"x": 4}).values == {
        "x": 4, "y": 6, "z": 12
    }
    assert predict(variable_projection(affine_graph), {"x": 4}).values == {
        "x": 4, "y": 9, "z": 18
    }
    assert predict(variable_projection(affine_graph), {"x": 1}).values == {
        "x": 1, "y": 3, "z": 6
    }
    assert predict(variable_projection(affine_graph), {"x": 2}).values == {
        "x": 2, "y": 5, "z": 10
    }
    assert predict(variable_projection(affine_graph), {"x": 5}).values == {
        "x": 5, "y": 11, "z": 22
    }

    # 手工 c4 回归对照（G3：外部受信构造的 h4/c4 双覆盖起点图，0029 §1.2）：
    # 候选 x+2 修复 c5 gap、保持 h4，但使已覆盖的 c4（期望 5/10）回归为 4/8；
    # 收紧后该回归被门控拦截（原为四关全过）。predict 读数保留回归事实见证。
    double_covered = g3()
    c4_regress = CandidatePatch("c4_regress", "y", INTERCEPT_BODY)
    c4_report = validate(
        double_covered, c4_regress, evidence(), probes(), ValidationConfig()
    )
    assert c4_report.passed is False
    assert c4_report.gates[1].reason == "covered_counterexample_regressed"
    regress_graph = materialize_candidate(double_covered, c4_regress)
    assert predict(variable_projection(double_covered), {"x": 2}).values == {
        "x": 2, "y": 5, "z": 10
    }
    assert predict(variable_projection(regress_graph), {"x": 2}).values == {
        "x": 2, "y": 4, "z": 8
    }
    assert predict(variable_projection(regress_graph), {"x": 1}).values == {
        "x": 1, "y": 3, "z": 6
    }
    assert predict(variable_projection(regress_graph), {"x": 4}).values == {
        "x": 4, "y": 6, "z": 12
    }

    # T3（G3）：affine 产物形状门控显式失败（0029 §3.2.3）。
    # 0042 §2 S3 更新：propose 失败按显式状态返回 trace（接口语义演进，
    # 原 0030 T3 的 pytest.raises 读数已在 0030 原文保留）。
    boundary = g3()
    boundary_json = boundary.to_json()
    boundary_hash = boundary.content_hash()
    boundary_gaps = detect(boundary, evidence())
    assert len(boundary_gaps) == 1
    assert boundary_gaps[0].evidence_id == "c5" and boundary_gaps[0].target == "y"
    assert boundary_gaps[0].actual == {"y": 9, "z": 18}
    assert boundary_gaps[0].expected == {"y": 6, "z": 12}
    boundary_trace = run(boundary)
    assert boundary_trace.status == "propose_failed"
    assert boundary_trace.candidates == ()
    assert boundary_trace.validations == ()
    assert boundary_trace.final_graph == boundary_trace.original_graph
    failed_event = boundary_trace.event_log.events[-1]
    assert failed_event.kind == "propose_failed"
    assert failed_event.payload["error"] == NEW_REJECTION
    assert [event.kind for event in boundary_trace.event_log.events] == [
        "detect", "propose_failed"
    ]
    assert boundary.to_json() == boundary_json
    assert boundary.content_hash() == boundary_hash
