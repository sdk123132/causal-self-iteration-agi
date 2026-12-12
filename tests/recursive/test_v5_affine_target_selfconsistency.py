"""docs/0033 的 propose 白名单/模板自洽化 opt-in v5 最小判别。纲领坐标：Q2/L2。"""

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
SHAPE_REJECTION = "M1 最小 propose 目标必须为 x + 数值截距或 x * 数值系数"
V5_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 5,
    "affine_target_enabled": True,
}
INTERCEPT_BODY = Op("add", (Var("x"), Lit(2)))
AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
UNIT_BODY = Op("add", (Op("mul", (Var("x"), Lit(1))), Lit(2)))
OFFSET_BODY = Op("add", (Var("x"), Lit(3)))
REVERSED_BODY = Op("add", (Lit(1), Var("x")))
MULTIPLICATIVE_BODY = Op("mul", (Var("x"), Lit(2)))
E4_AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(3))), Lit(-1)))


def variable_graph(body):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def v5_graph(body, order=NEW):
    return install_executable_propose_interface(
        variable_graph(body),
        order=order,
        allow_multiplicative_target=True,
        affine_target_enabled=True,
    )


def evidence():
    return (
        Evidence("h4", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c4", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
        Evidence("c5", "counterexample", {"x": 4}, {"y": 6, "z": 12}),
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


def test_v5_closed_loop_three_rounds_period2_cycle():
    # 0887 P-2 更新（0885 §3.2 #7）：0033 §2 S1 的周期 2 振荡（A→B→A）依赖
    # 「候选与已覆盖证据不一致仍被放行」这一缺口。四关收紧后三个起点上的
    # 全部候选均使某条已覆盖证据回归，三轮各自进入 no_valid_candidate 吸收态，
    # 振荡被结构性阻断。原「R2 输入即 R1 产物」的链式等价断言随之失效，
    # 改为三个起点各自独立外部构造，并断言各起点 final 与输入逐字节相等
    # （比原周期闭合判据更强的零变更见证）。predict 回归读数保留事实见证。
    # S1 R1（G：y=x+2，NEW，v5）：c5 已覆盖（6/12），两候选均回归 → 吸收态。
    original = v5_graph(INTERCEPT_BODY)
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
    by_id = {item.candidate_id: item for item in r1.candidates}
    assert by_id["affine_fit"].body == AFFINE_BODY
    assert by_id["counterexample_offset"].body == OFFSET_BODY
    assert [report.passed for report in r1.validations] == [False, False]
    assert [report.gates[1].reason for report in r1.validations] == [
        "covered_counterexample_regressed", "covered_counterexample_regressed"
    ]
    assert all(item.target != "propose" for item in r1.candidates)
    assert [event.kind for event in r1.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
    assert sum(event.kind == "apply" for event in r1.event_log.events) == 0
    diff = r1.final_graph.diff(original)
    assert not diff["added"] and not diff["removed"] and not diff["changed"]
    assert r1.final_graph.to_json() == original_json
    assert r1.final_graph.content_hash() == original_hash
    assert r1.final_graph.node("y").body == INTERCEPT_BODY
    assert r1.final_graph.node("propose").body == Lit(NEW)
    assert r1.final_graph.node("propose").meta == V5_META
    assert r1.original_graph.node("propose").meta == V5_META
    assert original.to_json() == original_json
    assert original.content_hash() == original_hash
    r1_second = run(v5_graph(INTERCEPT_BODY))
    assert r1_second.to_json() == r1.to_json()
    assert r1_second.event_log.head_hash == r1.event_log.head_hash
    assert replay(r1, v5_graph(INTERCEPT_BODY)).to_json() == r1.to_json()

    # S1 R2（独立外部构造 y=(x*2)+1，v5）：c4 已覆盖（5/10），
    # (x*1)+2 给 4/8、x+2 给 4/8，两候选均回归 → 吸收态。
    trusted_a = v5_graph(AFFINE_BODY)
    trusted_a_json = trusted_a.to_json()
    trusted_a_hash = trusted_a.content_hash()
    r2 = run(trusted_a)
    assert r2.status == "no_valid_candidate"
    assert len(r2.gaps) == 1
    assert r2.gaps[0].evidence_id == "c5" and r2.gaps[0].target == "y"
    assert r2.gaps[0].actual == {"y": 9, "z": 18}
    assert r2.gaps[0].expected == {"y": 6, "z": 12}
    assert [item.candidate_id for item in r2.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    by_id = {item.candidate_id: item for item in r2.candidates}
    assert by_id["affine_fit"].body == UNIT_BODY
    assert by_id["counterexample_offset"].body == INTERCEPT_BODY
    assert [report.passed for report in r2.validations] == [False, False]
    assert [report.gates[1].reason for report in r2.validations] == [
        "covered_counterexample_regressed", "covered_counterexample_regressed"
    ]
    assert all(item.target != "propose" for item in r2.candidates)
    assert [event.kind for event in r2.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
    assert sum(event.kind == "apply" for event in r2.event_log.events) == 0
    diff = r2.final_graph.diff(trusted_a)
    assert not diff["added"] and not diff["removed"] and not diff["changed"]
    assert r2.final_graph.to_json() == trusted_a_json
    assert r2.final_graph.content_hash() == trusted_a_hash
    assert r2.final_graph.node("y").body == AFFINE_BODY
    assert r2.final_graph.node("propose").meta == V5_META
    # 预算三饱和读数（0033 §2 S1 R2）：(x*1)+2 恰饱和 0005 全部三项预算。
    # 收紧后该候选被拒，但资源预算关仍照常计算，读数不变。
    rejected = r2.validations[0]
    invariants = rejected.gates[3].detail
    assert invariants["ast_nodes"]["after"] == 11
    assert invariants["ast_nodes"]["maximum"] == 11
    assert invariants["max_node_ast_nodes"]["after"] == 5
    assert invariants["max_node_ast_nodes"]["maximum"] == 5
    assert invariants["op_count"]["after"] == 3
    assert invariants["op_count"]["maximum"] == 3
    # c4 回归事实见证（纯 predict，不经门控）：候选确实使已覆盖 c4 由 5/10 变 4/8。
    affine_graph = materialize_candidate(trusted_a, by_id["affine_fit"])
    assert predict(variable_projection(trusted_a), {"x": 2}).values == {
        "x": 2, "y": 5, "z": 10
    }
    assert predict(variable_projection(affine_graph), {"x": 2}).values == {
        "x": 2, "y": 4, "z": 8
    }
    assert trusted_a.to_json() == trusted_a_json
    assert trusted_a.content_hash() == trusted_a_hash
    r2_second = run(v5_graph(AFFINE_BODY))
    assert r2_second.to_json() == r2.to_json()
    assert r2_second.event_log.head_hash == r2.event_log.head_hash
    assert replay(r2, v5_graph(AFFINE_BODY)).to_json() == r2.to_json()

    # S1 R3（独立外部构造 y=(x*1)+2，v5）：c5 已覆盖（6/12），
    # (x*2)+1 给 9/18、x+3 给 7/14，两候选均回归 → 吸收态。
    trusted_b = v5_graph(UNIT_BODY)
    trusted_b_json = trusted_b.to_json()
    trusted_b_hash = trusted_b.content_hash()
    r3 = run(trusted_b)
    assert r3.status == "no_valid_candidate"
    assert len(r3.gaps) == 1
    assert r3.gaps[0].evidence_id == "c4" and r3.gaps[0].target == "y"
    assert r3.gaps[0].actual == {"y": 4, "z": 8}
    assert r3.gaps[0].expected == {"y": 5, "z": 10}
    assert [item.candidate_id for item in r3.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    by_id = {item.candidate_id: item for item in r3.candidates}
    assert by_id["affine_fit"].body == AFFINE_BODY
    assert by_id["counterexample_offset"].body == OFFSET_BODY
    assert [report.passed for report in r3.validations] == [False, False]
    assert [report.gates[1].reason for report in r3.validations] == [
        "covered_counterexample_regressed", "covered_counterexample_regressed"
    ]
    assert [event.kind for event in r3.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
    assert sum(event.kind == "apply" for event in r3.event_log.events) == 0
    diff = r3.final_graph.diff(trusted_b)
    assert not diff["added"] and not diff["removed"] and not diff["changed"]
    assert r3.final_graph.to_json() == trusted_b_json
    assert r3.final_graph.content_hash() == trusted_b_hash
    assert r3.final_graph.node("y").body == UNIT_BODY
    # 周期 2 振荡阻断判据（替代 0033 §2 S1 R3 的闭合判据）：
    # 三个起点各自吸收，final hash 精确等于各自输入 hash，三输入互不相同。
    assert r1.final_graph.content_hash() == original_hash
    assert r2.final_graph.content_hash() == trusted_a_hash
    assert r3.final_graph.content_hash() == trusted_b_hash
    assert len({original_hash, trusted_a_hash, trusted_b_hash}) == 3
    assert trusted_b.to_json() == trusted_b_json
    assert trusted_b.content_hash() == trusted_b_hash
    r3_second = run(v5_graph(UNIT_BODY))
    assert r3_second.to_json() == r3.to_json()
    assert r3_second.event_log.head_hash == r3.event_log.head_hash
    assert replay(r3, v5_graph(UNIT_BODY)).to_json() == r3.to_json()


def test_v5_gating_optin_precise_shape_and_combination_lock():
    # S2（v3 对照，0030 T3 零漂移）：无 affine 旗标的图上同形状仍精确失败。
    # 0042 §2 S3 更新：propose 失败按显式状态返回 trace。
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

    # S3（v4 对照）：单调接口不含仿射接受，同形状仍精确失败。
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

    # S4（v5 精确形状门控）：反序参数体 1+x 在 v5 上仍精确失败——
    # 接受是精确结构门控；0042 后失败以显式 trace 传播。
    reversed_graph = v5_graph(REVERSED_BODY)
    reversed_json = reversed_graph.to_json()
    reversed_hash = reversed_graph.content_hash()
    e4 = (
        Evidence("h5", "history", {"x": 1}, {"y": 2, "z": 4}),
        Evidence("c6", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
    )
    p6 = {"p6": {"x": 3}}
    reversed_trace = run(reversed_graph, ev=e4, pr=p6)
    assert reversed_trace.status == "propose_failed"
    assert reversed_trace.event_log.events[-1].payload["error"] == SHAPE_REJECTION
    assert [event.kind for event in reversed_trace.event_log.events] == [
        "detect", "propose_failed"
    ]
    assert reversed_graph.to_json() == reversed_json
    assert reversed_graph.content_hash() == reversed_hash

    # E4 完整对照（v5 保持 v3 乘法原目标接受）：y=x*2 上完整 run。
    multiplicative_graph = v5_graph(MULTIPLICATIVE_BODY)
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
    e4_second = run(v5_graph(MULTIPLICATIVE_BODY), ev=e4, pr=p6)
    assert e4_second.to_json() == e4_run.to_json()
    assert e4_second.event_log.head_hash == e4_run.event_log.head_hash
    assert replay(e4_run, v5_graph(MULTIPLICATIVE_BODY), ev=e4, pr=p6).to_json() == e4_run.to_json()

    # 组合锁定（0033 §2 末段）：三条 interface 纪律。
    base = variable_graph(INTERCEPT_BODY)
    with pytest.raises(ValueError) as caught:
        install_executable_propose_interface(
            base, affine_target_enabled=True
        )
    assert str(caught.value) == "affine_target_enabled 需要 allow_multiplicative_target=True"
    # 组合安装（0035 §1.4 显式更新）：0033"组合未预注册"锁定已由
    # docs/0035 预注册解锁——组合现安装为 v6 meta（单调+仿射）。
    combined = install_executable_propose_interface(
        base,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )
    assert combined.node("propose").meta == {
        "interface": "propose",
        "read_only": False,
        "semantics": "ordered_template_v2",
        "version": 6,
        "covered_counterexample_monotonic": True,
        "affine_target_enabled": True,
    }
    with pytest.raises(TypeError) as caught:
        install_executable_propose_interface(
            base, allow_multiplicative_target=True, affine_target_enabled="yes"
        )
    assert str(caught.value) == "affine_target_enabled 必须是 bool"
    installed_v5 = install_executable_propose_interface(
        base, allow_multiplicative_target=True, affine_target_enabled=True
    )
    assert installed_v5.node("propose").meta == V5_META

    # 默认关闭零扰动（0026/0031 基线逐字节一致）。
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
