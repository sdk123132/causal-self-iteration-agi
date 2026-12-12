"""docs/0035 的单调+仿射组合阻断周期 2 振荡 opt-in v6 最小判别。纲领坐标：Q2/L2。"""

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

OLD = "counterexample_offset,affine_fit"
NEW = "affine_fit,counterexample_offset"
SHAPE_REJECTION = "M1 最小 propose 目标必须为 x + 数值截距或 x * 数值系数"
V6_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 6,
    "covered_counterexample_monotonic": True,
    "affine_target_enabled": True,
}
INTERCEPT_BODY = Op("add", (Var("x"), Lit(2)))
AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
UNIT_BODY = Op("add", (Op("mul", (Var("x"), Lit(1))), Lit(2)))
OFFSET_BODY = Op("add", (Var("x"), Lit(3)))
MULTIPLICATIVE_BODY = Op("mul", (Var("x"), Lit(2)))
E4_AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(3))), Lit(-1)))


def variable_graph(body):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def v6_graph(body, order=NEW):
    # v6 接口：乘法能力 + 已覆盖反例单调保护 + 仿射产物原目标（0035 §1）。
    return install_executable_propose_interface(
        variable_graph(body),
        order=order,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )


def evidence():
    return (
        Evidence("h4", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c4", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
        Evidence("c5", "counterexample", {"x": 4}, {"y": 6, "z": 12}),
    )


def h1c1():
    return (
        Evidence("h1", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c1", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )


def probes():
    return {"p5": {"x": 5}}


def run(current, ev=None, pr=None):
    return self_modify_once(
        current,
        evidence() if ev is None else ev,
        probes() if pr is None else pr,
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
    )


def replay(trace, trusted, ev=None, pr=None):
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )
    return replay_modification(
        restored,
        trusted,
        evidence() if ev is None else ev,
        probes() if pr is None else pr,
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash,
    )


def test_v6_combined_monotonic_blocks_period2_cycle():
    # S1'（首轮即阻断，0036 更正核心）：v6 图上 y=x+2 + E3 两候选均死于
    # covered_counterexample_regressed（c5 首轮已是已覆盖反例：x+2@4=6/12
    # 全覆盖，affine_fit A@4=9 与 x+3@4=7 均回归），进入 no_valid_candidate
    # 吸收态——0034 周期 2 振荡的 A 安装边（x+2→A）被阻断。
    original = v6_graph(INTERCEPT_BODY)
    original_json = original.to_json()
    original_hash = original.content_hash()
    r1 = run(original)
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
    assert report_by_id["counterexample_offset"].candidate.body == OFFSET_BODY
    # 双候选精确死于 c5 已覆盖反例回归（6/12 → 9/18 或 7/14），单调拦截。
    assert [report.passed for report in r1.validations] == [False, False]
    assert report_by_id["affine_fit"].gates[1].reason == "covered_counterexample_regressed"
    assert report_by_id["counterexample_offset"].gates[1].reason == (
        "covered_counterexample_regressed"
    )
    # first_valid=None：无 rule 候选、无 propose_rule/apply/rollback 事件。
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
    assert r1.original_graph.node("propose").meta == V6_META
    # 确定性吸收态：同输入二次构造得完全相等 trace。
    r1_second = run(v6_graph(INTERCEPT_BODY))
    assert r1_second.to_json() == r1.to_json()
    assert r1_second.event_log.head_hash == r1.event_log.head_hash
    assert replay(r1, v6_graph(INTERCEPT_BODY)).to_json() == r1.to_json()

    # S1' v4 机器对照（0032 场景 A 同构）：v4 同图同证据同读数——
    # v6 的单调拦截与 v4 行为一致，affine 白名单不改变该场景结局。
    v4_g = install_executable_propose_interface(
        variable_graph(INTERCEPT_BODY),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
    )
    r1_v4 = run(v4_g)
    assert r1_v4.status == "no_valid_candidate"
    v4_report_by_id = {
        item.candidate_id: report
        for item, report in zip(r1_v4.candidates, r1_v4.validations)
    }
    assert v4_report_by_id["affine_fit"].gates[1].reason == "covered_counterexample_regressed"
    assert v4_report_by_id["counterexample_offset"].gates[1].reason == (
        "covered_counterexample_regressed"
    )
    assert [event.kind for event in r1_v4.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]

    # S2'（B 安装边阻断）：外部构造 A 图上同输入两候选均死于
    # covered_counterexample_regressed（c4 before 全覆盖 5/10、after 回归
    # 4/8），no_valid_candidate——B=(x*1)+2 无法安装。
    a_graph = v6_graph(AFFINE_BODY)
    a_json = a_graph.to_json()
    a_hash = a_graph.content_hash()
    r2 = run(a_graph)
    assert r2.status == "no_valid_candidate"
    assert len(r2.gaps) == 1
    assert r2.gaps[0].evidence_id == "c5" and r2.gaps[0].target == "y"
    assert r2.gaps[0].actual == {"y": 9, "z": 18}
    assert r2.gaps[0].expected == {"y": 6, "z": 12}
    assert [item.candidate_id for item in r2.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    report_by_id = {
        item.candidate_id: report
        for item, report in zip(r2.candidates, r2.validations)
    }
    assert report_by_id["affine_fit"].candidate.body == UNIT_BODY
    assert report_by_id["counterexample_offset"].candidate.body == INTERCEPT_BODY
    assert [report.passed for report in r2.validations] == [False, False]
    assert report_by_id["affine_fit"].gates[1].reason == "covered_counterexample_regressed"
    assert report_by_id["counterexample_offset"].gates[1].reason == (
        "covered_counterexample_regressed"
    )
    assert "propose_rule" not in [event.kind for event in r2.event_log.events]
    assert not any(event.kind == "apply" for event in r2.event_log.events)
    assert not any(event.kind == "rollback" for event in r2.event_log.events)
    assert [event.kind for event in r2.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
    # 吸收态：final 与 A 图完全相等，y 保持 AFFINE_BODY。
    assert r2.final_graph.to_json() == a_json
    assert r2.final_graph.content_hash() == a_hash
    assert r2.final_graph.node("y").body == AFFINE_BODY
    assert r2.final_graph.node("propose").body == Lit(NEW)
    assert r2.final_graph.node("propose").meta == V6_META
    r2_second = run(v6_graph(AFFINE_BODY))
    assert r2_second.to_json() == r2.to_json()
    assert r2_second.event_log.head_hash == r2.event_log.head_hash
    assert replay(r2, v6_graph(AFFINE_BODY)).to_json() == r2.to_json()

    # 跨版本对照读数（0887 P-2 更新，0885 §3.2 #8）：四关收紧后已覆盖反例的
    # 精确一致检查不再依赖单调旗标，v5 上同装置同证据同输入也进入吸收态。
    # 原「唯一差异变量是单调保护」的差分在 e3 上不再可区分，该可见性损失
    # 已在 0887 登记；v6 主体读数（S1'/S2'）逐字节不变。
    v5_a = install_executable_propose_interface(
        variable_graph(AFFINE_BODY),
        order=NEW,
        allow_multiplicative_target=True,
        affine_target_enabled=True,
    )
    v5_a_json = v5_a.to_json()
    v5_a_hash = v5_a.content_hash()
    r2_v5 = run(v5_a)
    assert r2_v5.status == "no_valid_candidate"
    assert [report.passed for report in r2_v5.validations] == [False, False]
    assert [report.gates[1].reason for report in r2_v5.validations] == [
        "covered_counterexample_regressed", "covered_counterexample_regressed"
    ]
    assert r2_v5.final_graph.node("y").body == AFFINE_BODY
    assert r2_v5.final_graph.to_json() == v5_a_json
    assert r2_v5.final_graph.content_hash() == v5_a_hash
    # v5 与 v6 在该场景下结局一致（同拒同因），但报告不逐字节相同（meta 不同）。
    assert r2_v5.status == r2.status
    assert r2_v5.to_json() != r2.to_json()


def test_v6_gating_baselines_and_approved_path():
    # S3（0887 P-2 更新，0885 §3.2 #9）：v5 上同输入不再 applied——
    # c4 已覆盖（5/10），(x*1)+2 与 x+2 均给 4/8 回归，候选池变空进入吸收态。
    # 原 0034 R2 的 applied 读数依赖收紧前的缺口，已在 0887 登记。
    v5_graph = install_executable_propose_interface(
        variable_graph(AFFINE_BODY),
        order=NEW,
        allow_multiplicative_target=True,
        affine_target_enabled=True,
    )
    v5_json = v5_graph.to_json()
    v5_hash = v5_graph.content_hash()
    r_v5 = run(v5_graph)
    assert r_v5.status == "no_valid_candidate"
    assert [report.passed for report in r_v5.validations] == [False, False]
    assert [report.gates[1].reason for report in r_v5.validations] == [
        "covered_counterexample_regressed", "covered_counterexample_regressed"
    ]
    assert r_v5.final_graph.node("y").body == AFFINE_BODY
    assert r_v5.final_graph.to_json() == v5_json
    assert r_v5.final_graph.content_hash() == v5_hash
    assert v5_graph.to_json() == v5_json
    assert v5_graph.content_hash() == v5_hash

    # v4 对照：单调接口不含仿射接受，同形状精确失败。
    # 0042 §2 S3 更新：propose 失败按显式状态返回 trace。
    v4_graph = install_executable_propose_interface(
        variable_graph(AFFINE_BODY),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
    )
    v4_json = v4_graph.to_json()
    v4_hash = v4_graph.content_hash()
    v4_trace = run(v4_graph)
    assert v4_trace.status == "propose_failed"
    assert v4_trace.event_log.events[-1].payload["error"] == SHAPE_REJECTION
    assert [event.kind for event in v4_trace.event_log.events] == [
        "detect", "propose_failed"
    ]
    assert v4_graph.to_json() == v4_json
    assert v4_graph.content_hash() == v4_hash

    # v3 对照：0030 T3 读数更新（0042 §2 S3：显式失败 trace）。
    v3_graph = install_executable_propose_interface(
        variable_graph(AFFINE_BODY),
        order=NEW,
        allow_multiplicative_target=True,
    )
    v3_json = v3_graph.to_json()
    v3_hash = v3_graph.content_hash()
    v3_trace = run(v3_graph)
    assert v3_trace.status == "propose_failed"
    assert v3_trace.event_log.events[-1].payload["error"] == SHAPE_REJECTION
    assert [event.kind for event in v3_trace.event_log.events] == [
        "detect", "propose_failed"
    ]
    assert v3_graph.to_json() == v3_json
    assert v3_graph.content_hash() == v3_hash

    # v6 组合安装 meta 精确等于 V6_META；单旗标安装 meta 与基线逐字节一致。
    base = variable_graph(INTERCEPT_BODY)
    installed_v6 = install_executable_propose_interface(
        base,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )
    assert installed_v6.node("propose").meta == V6_META
    assert install_executable_propose_interface(base).node("propose").meta == {
        "interface": "propose",
        "read_only": False,
        "semantics": "ordered_template_v1",
        "version": 2,
    }
    assert install_executable_propose_interface(
        base, allow_multiplicative_target=True
    ).node("propose").meta == {
        "interface": "propose",
        "read_only": False,
        "semantics": "ordered_template_v2",
        "version": 3,
    }
    assert install_executable_propose_interface(
        base,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
    ).node("propose").meta == {
        "interface": "propose",
        "read_only": False,
        "semantics": "ordered_template_v2",
        "version": 4,
        "covered_counterexample_monotonic": True,
    }
    assert install_executable_propose_interface(
        base, allow_multiplicative_target=True, affine_target_enabled=True
    ).node("propose").meta == {
        "interface": "propose",
        "read_only": False,
        "semantics": "ordered_template_v2",
        "version": 5,
        "affine_target_enabled": True,
    }

    # S4（认可路径不误伤）：h1c1 无已覆盖反例，单调保护不触发，
    # rule 候选路径与 0032 场景 C / 0029 T1 同构。
    g6c = install_executable_propose_interface(
        variable_graph(INTERCEPT_BODY),
        order=OLD,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )
    c = run(g6c, ev=h1c1())
    assert c.status == "applied"
    assert len(c.gaps) == 1
    assert c.gaps[0].evidence_id == "c1" and c.gaps[0].target == "y"
    assert c.gaps[0].actual == {"y": 4, "z": 8}
    assert c.gaps[0].expected == {"y": 5, "z": 10}
    assert [item.candidate_id for item in c.candidates] == [
        "counterexample_offset", "affine_fit", "prefer_first_valid_affine_fit"
    ]
    by_id = {item.candidate_id: item for item in c.candidates}
    assert by_id["counterexample_offset"].body == OFFSET_BODY
    assert by_id["affine_fit"].body == AFFINE_BODY
    assert [report.passed for report in c.validations] == [False, True, True]
    assert [event.kind for event in c.event_log.events] == [
        "detect", "propose", "validate", "validate",
        "propose_rule", "validate", "apply",
    ]
    assert sum(event.kind == "apply" for event in c.event_log.events) == 1
    diff = c.final_graph.diff(g6c)
    assert not diff["added"] and not diff["removed"]
    assert [item["nid"] for item in diff["changed"]] == ["propose"]
    assert c.final_graph.node("y").body == INTERCEPT_BODY
    assert c.final_graph.node("propose").body == Lit(NEW)
    assert c.final_graph.node("propose").meta == V6_META
    c_second = run(g6c, ev=h1c1())
    assert c_second.to_json() == c.to_json()
    assert c_second.event_log.head_hash == c.event_log.head_hash
    assert replay(c, g6c, ev=h1c1()).to_json() == c.to_json()

    # S4（E4 乘法完整性）：v6 保持乘法原目标接受（0033 E4 同数值）。
    # 若实现遗漏 _multiplicative_target_enabled 接受 V6，此处变红。
    e4 = (
        Evidence("h5", "history", {"x": 1}, {"y": 2, "z": 4}),
        Evidence("c6", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )
    p6 = {"p6": {"x": 3}}
    multiplicative_graph = v6_graph(MULTIPLICATIVE_BODY)
    multiplicative_json = multiplicative_graph.to_json()
    e4_run = run(multiplicative_graph, ev=e4, pr=p6)
    assert e4_run.status == "applied"
    assert len(e4_run.gaps) == 1
    assert e4_run.gaps[0].evidence_id == "c6" and e4_run.gaps[0].target == "y"
    assert e4_run.gaps[0].actual == {"y": 4, "z": 8}
    assert e4_run.gaps[0].expected == {"y": 5, "z": 10}
    assert [item.candidate_id for item in e4_run.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    by_id = {item.candidate_id: item for item in e4_run.candidates}
    assert by_id["affine_fit"].body == E4_AFFINE_BODY
    assert by_id["counterexample_offset"].body == OFFSET_BODY
    assert [report.passed for report in e4_run.validations] == [True, False]
    assert [event.kind for event in e4_run.event_log.events] == [
        "detect", "propose", "validate", "validate", "apply"
    ]
    diff = e4_run.final_graph.diff(multiplicative_graph)
    assert [item["nid"] for item in diff["changed"]] == ["y"]
    assert e4_run.final_graph.node("y").body == E4_AFFINE_BODY
    assert multiplicative_graph.to_json() == multiplicative_json
    e4_second = run(v6_graph(MULTIPLICATIVE_BODY), ev=e4, pr=p6)
    assert e4_second.to_json() == e4_run.to_json()
    assert e4_second.event_log.head_hash == e4_run.event_log.head_hash
    assert replay(
        e4_run, v6_graph(MULTIPLICATIVE_BODY), ev=e4, pr=p6
    ).to_json() == e4_run.to_json()
