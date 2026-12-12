"""docs/0039 的第二证据集吸收态边界判别：存在解证据集 E7 上 v6 行为判
"保护与收敛不冲突"。纲领坐标：Q2/L2。

S1：E7（h7/c7 两点确定 y=(x*4)-1，仿射模板宇宙内有解）上 v6 闭环单步
收敛（R1 applied 到解、R2 no_gap 不动点），v5 同读数对照（保护未触发时
行为一致）；S2：E3 阻断读数零漂移复现（0037 S1' 同构）——同装置、跨
证据集的"无解阻断 + 有解收敛"对偶判别。
"""

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
)
from causal_rsi.recursive import install_executable_propose_interface

NEW = "affine_fit,counterexample_offset"
V6_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 6,
    "covered_counterexample_monotonic": True,
    "affine_target_enabled": True,
}
INTERCEPT_BODY = Op("add", (Var("x"), Lit(2)))  # y = x+2
E7_AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(4))), Lit(-1)))  # y = (x*4)-1
E7_OFFSET_BODY = Op("add", (Var("x"), Lit(5)))  # y = x+5
AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))  # E3 对照


def variable_graph(body):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def v6_graph(body):
    # v6 接口（0039 §0）：乘法能力 + 已覆盖反例单调保护 + 仿射产物原目标。
    return install_executable_propose_interface(
        variable_graph(body),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )


def e7():
    return (
        Evidence("h7", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c7", "counterexample", {"x": 2}, {"y": 7, "z": 14}),
    )


def e3():
    # 与 0037 冻结值逐字节一致。
    return (
        Evidence("h4", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c4", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
        Evidence("c5", "counterexample", {"x": 4}, {"y": 6, "z": 12}),
    )


def run(current, ev, pr):
    return self_modify_once(
        current,
        ev,
        pr,
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
    )


def replay(trace, trusted, ev, pr):
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )
    return replay_modification(
        restored,
        trusted,
        ev,
        pr,
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash,
    )


def test_v6_second_evidence_set_converges():
    # S1（E7 有解收敛，0039 §1）：v6 图 y=x+2 + E7 + p7——R1 applied 到解
    # (x*4)-1（单调分支不触发：c7 before 无覆盖，走 not_explained 后被
    # 解释），R2 同输入 no_gap 单步收敛不动点。
    p7 = {"p7": {"x": 3}}
    original = v6_graph(INTERCEPT_BODY)
    original_json = original.to_json()
    original_hash = original.content_hash()

    r1 = run(original, e7(), p7)
    assert r1.status == "applied"
    assert r1.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
    assert len(r1.gaps) == 1
    assert r1.gaps[0].evidence_id == "c7" and r1.gaps[0].target == "y"
    assert r1.gaps[0].actual == {"y": 4, "z": 8}
    assert r1.gaps[0].expected == {"y": 7, "z": 14}
    assert [item.candidate_id for item in r1.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    report_by_id = {
        item.candidate_id: report
        for item, report in zip(r1.candidates, r1.validations)
    }
    assert report_by_id["affine_fit"].candidate.body == E7_AFFINE_BODY
    assert report_by_id["counterexample_offset"].candidate.body == E7_OFFSET_BODY
    # 有解收敛：affine_fit 全过；offset 使 h7 回归（eid 序 h7 先于 c7 检查）。
    assert [report.passed for report in r1.validations] == [True, False]
    assert report_by_id["counterexample_offset"].gates[1].reason == (
        "history_coverage_regressed"
    )
    # first_valid=0：不触发 rule 路径（存在解收敛不经过 propose 修改）。
    assert "propose_rule" not in [event.kind for event in r1.event_log.events]
    assert [event.kind for event in r1.event_log.events] == [
        "detect", "propose", "validate", "validate", "apply"
    ]
    diff = r1.final_graph.diff(original)
    assert not diff["added"] and not diff["removed"]
    assert [item["nid"] for item in diff["changed"]] == ["y"]
    assert r1.final_graph.node("y").body == E7_AFFINE_BODY
    assert r1.final_graph.node("propose").body == Lit(NEW)
    assert r1.final_graph.node("propose").meta == V6_META
    assert r1.original_graph.node("propose").meta == V6_META
    # G4 预算恰好通过：AST 9->11/11、max_node 3->5/5、ops 2->3/3。
    invariants_detail = report_by_id["affine_fit"].gates[3].detail
    assert invariants_detail["ast_nodes"] == {
        "before": 9, "after": 11, "maximum": 11
    }
    assert invariants_detail["max_node_ast_nodes"] == {"after": 5, "maximum": 5}
    assert invariants_detail["op_count"] == {"before": 2, "after": 3, "maximum": 3}
    # 输入图零就地修改；二次构造与独立受信 replay 零漂移。
    assert original.to_json() == original_json
    assert original.content_hash() == original_hash
    r1_second = run(v6_graph(INTERCEPT_BODY), e7(), p7)
    assert r1_second.to_json() == r1.to_json()
    assert r1_second.event_log.head_hash == r1.event_log.head_hash
    assert replay(r1, v6_graph(INTERCEPT_BODY), e7(), p7).to_json() == r1.to_json()

    # R2（链式第二轮）：输入=R1.final，同证据同探针——全覆盖 -> no_gap，
    # 单步收敛不动点：R2.final == R1.final。
    r2 = run(r1.final_graph, e7(), p7)
    assert r2.status == "no_gap"
    assert r2.gaps == () and r2.candidates == () and r2.validations == ()
    assert r2.final_graph.to_json() == r1.final_graph.to_json()
    assert r2.final_graph.content_hash() == r1.final_graph.content_hash()
    assert r2.final_graph.node("y").body == E7_AFFINE_BODY
    assert [event.kind for event in r2.event_log.events] == ["detect", "no_gap"]
    r2_second = run(r1.final_graph, e7(), p7)
    assert r2_second.to_json() == r2.to_json()
    assert r2_second.event_log.head_hash == r2.event_log.head_hash
    assert replay(r2, r1.final_graph, e7(), p7).to_json() == r2.to_json()

    # v5 对照（0039 §1）：无单调保护同 E7 同输入同读数——保护未触发时
    # v6 与 v5 行为一致。
    v5_g = install_executable_propose_interface(
        variable_graph(INTERCEPT_BODY),
        order=NEW,
        allow_multiplicative_target=True,
        affine_target_enabled=True,
    )
    r1_v5 = run(v5_g, e7(), p7)
    assert r1_v5.status == "applied"
    assert [report.passed for report in r1_v5.validations] == [True, False]
    assert r1_v5.final_graph.node("y").body == E7_AFFINE_BODY


def test_v6_e3_blocking_zero_drift():
    # S2（E3 阻断零漂移复现，0037 S1' 同构）：同 v6 装置、E3 无解宇宙
    # （三点不共线）——no_valid_candidate 吸收态读数与 0037 逐字节一致。
    p5 = {"p5": {"x": 5}}
    original = v6_graph(INTERCEPT_BODY)
    original_json = original.to_json()
    original_hash = original.content_hash()

    r1 = run(original, e3(), p5)
    assert r1.status == "no_valid_candidate"
    assert r1.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
    assert len(r1.gaps) == 1
    assert r1.gaps[0].evidence_id == "c4" and r1.gaps[0].target == "y"
    assert r1.gaps[0].actual == {"y": 4, "z": 8}
    assert r1.gaps[0].expected == {"y": 5, "z": 10}
    assert [item.candidate_id for item in r1.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    report_by_id = {
        item.candidate_id: report
        for item, report in zip(r1.candidates, r1.validations)
    }
    assert report_by_id["affine_fit"].candidate.body == AFFINE_BODY
    assert [report.passed for report in r1.validations] == [False, False]
    assert report_by_id["affine_fit"].gates[1].reason == (
        "covered_counterexample_regressed"
    )
    assert report_by_id["counterexample_offset"].gates[1].reason == (
        "covered_counterexample_regressed"
    )
    assert "propose_rule" not in [event.kind for event in r1.event_log.events]
    assert not any(event.kind == "apply" for event in r1.event_log.events)
    assert not any(event.kind == "rollback" for event in r1.event_log.events)
    assert [event.kind for event in r1.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
    # 吸收态：final 与输入图完全相等，y 保持 x+2。
    assert r1.final_graph.to_json() == original_json
    assert r1.final_graph.content_hash() == original_hash
    assert r1.final_graph.node("y").body == INTERCEPT_BODY
    assert r1.final_graph.node("propose").body == Lit(NEW)
    assert r1.final_graph.node("propose").meta == V6_META
    r1_second = run(v6_graph(INTERCEPT_BODY), e3(), p5)
    assert r1_second.to_json() == r1.to_json()
    assert r1_second.event_log.head_hash == r1.event_log.head_hash
    assert replay(r1, v6_graph(INTERCEPT_BODY), e3(), p5).to_json() == r1.to_json()
