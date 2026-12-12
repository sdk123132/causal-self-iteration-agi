"""docs/0079 的 Q5 判别域扩张：多变量／非 int float／更长链三子域。
纲领坐标：Q5/L2（L5 前置）。

S1m/S2m/S3m：V8/V7 多变量装置（M9: y=x1+2*x2 + E9/E10 + 自定义预算
    config(11,7,3)）——V8 吸收态／V8 不动点／V7 **0889 P-2 后亦为吸收态**
    （原周期 2 振荡读数失效，见 docs/0889 §4/§5）。
S1f/S2f/S3f：v6/v5 + float 精确二进制分数证据（E3f/E7f，零生产修改）。
S1c/S2c/S3c：v6/v5 + 4 节点链（C11 + E11/E12 + 自定义预算 config(14,5,4)，
    零生产修改）。
S5：9 场景全部 45 轮 status ∈ 六终态集 + NC3 disabled 对照。
NC1：旗标关闭 propose_failed；NC2：奇异 det=0 propose_failed；
NC5：默认预算 G4 拒绝（预算负载见证）。

生产唯一写集 rule.py/interface.py/propose.py（0079 §2）；既有测试零修改。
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
V8_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 8,
    "multivariable_target_enabled": True,
    "covered_counterexample_monotonic": True,
}
V7_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 7,
    "multivariable_target_enabled": True,
}
V6_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 6,
    "covered_counterexample_monotonic": True,
    "affine_target_enabled": True,
}
V5_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 5,
    "affine_target_enabled": True,
}

# 多变量装置体（0079 §1.2 冻结）：O=原体 y=x1+2*x2；F=拟合体 y=2*x1+x2。
MULTIVAR_BODY = Op("add", (
    Op("mul", (Var("x1"), Lit(1))),
    Op("mul", (Var("x2"), Lit(2))),
))
FIT_BODY = Op("add", (
    Op("mul", (Var("x1"), Lit(2))),
    Op("mul", (Var("x2"), Lit(1))),
))
# float 子域体（0079 §1.3 冻结）。
INTERCEPT_BODY = Op("add", (Var("x"), Lit(2)))  # y = x+2（0062 装置复用）
AFFINEF_BODY = Op("add", (Op("mul", (Var("x"), Lit(1.75))), Lit(1.625)))
UNITF_BODY = Op("add", (Op("mul", (Var("x"), Lit(1))), Lit(2)))
OFFSET275_BODY = Op("add", (Var("x"), Lit(2.75)))
# 更长链子域体（0079 §1.4 冻结）。
AFFINEC_BODY = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
UNITC_BODY = Op("add", (Op("mul", (Var("x"), Lit(1))), Lit(2)))
OFFSET3_BODY = Op("add", (Var("x"), Lit(3)))

# loop.py finish() 全部终态（0062 §3 S5 冻结同款）。
TERMINAL_STATES = {
    "disabled", "no_gap", "propose_failed",
    "no_valid_candidate", "rolled_back", "applied",
}

# 0079 §1.2/§1.4 冻结自定义预算；float 子域用默认 ValidationConfig()。
MV_CONFIG = ValidationConfig(max_total_ast_nodes=11, max_node_ast_nodes=7, max_total_ops=3)
CHAIN_CONFIG = ValidationConfig(max_total_ast_nodes=14, max_node_ast_nodes=5, max_total_ops=4)
DEFAULT_CONFIG = ValidationConfig()

P9 = {"p9": {"x1": 3, "x2": 1}}
P10 = {"p10": {"x1": 3, "x2": 1}}
P5F = {"p5f": {"x": 2.5}}
P7F = {"p7f": {"x": 2.5}}
P11 = {"p11": {"x": 3}}
P12 = {"p12": {"x": 3}}


def multivar_graph():
    # M9（0079 §1.2 冻结）：y = x1 + 2*x2。
    return CausalIR([
        Node("x1", "variable", (), Lit(0), {}),
        Node("x2", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x1", "x2"), MULTIVAR_BODY, {}),
    ])


def v8_graph():
    # 多变量 + 单调保护（吸收态/不动点装置，角色对应 v6）。
    return install_executable_propose_interface(
        multivar_graph(),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        multivariable_target_enabled=True,
    )


def v7_graph():
    # 多变量、无单调保护（振荡见证装置，角色对应 v5）。
    return install_executable_propose_interface(
        multivar_graph(),
        order=NEW,
        allow_multiplicative_target=True,
        multivariable_target_enabled=True,
    )


def float_graph():
    # 0062 装置复用：x -> y=x+2 -> z=2y（float 值域仅进入证据）。
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), INTERCEPT_BODY, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def v6_float_graph():
    return install_executable_propose_interface(
        float_graph(),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )


def v5_float_graph():
    return install_executable_propose_interface(
        float_graph(),
        order=NEW,
        allow_multiplicative_target=True,
        affine_target_enabled=True,
    )


def chain_graph():
    # C11（0079 §1.4 冻结）：x -> y=x+2 -> z=y+1 -> w=z+1。
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(2))), {}),
        Node("z", "variable", ("y",), Op("add", (Var("y"), Lit(1))), {}),
        Node("w", "variable", ("z",), Op("add", (Var("z"), Lit(1))), {}),
    ])


def v6_chain_graph():
    return install_executable_propose_interface(
        chain_graph(),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )


def v5_chain_graph():
    return install_executable_propose_interface(
        chain_graph(),
        order=NEW,
        allow_multiplicative_target=True,
        affine_target_enabled=True,
    )


def e9():
    # 无解宇宙（0079 §1.2 冻结）：h9 覆盖；c9a gap；c9b 覆盖。
    return (
        Evidence("h9", "history", {"x1": 1, "x2": 1}, {"y": 3}),
        Evidence("c9a", "counterexample", {"x1": 2, "x2": 1}, {"y": 5}),
        Evidence("c9b", "counterexample", {"x1": 1, "x2": 2}, {"y": 5}),
    )


def e10():
    # 有解宇宙（0079 §1.2 冻结）：两点确定 y=2*x1+x2。
    return (
        Evidence("h10", "history", {"x1": 1, "x2": 1}, {"y": 3}),
        Evidence("c10", "counterexample", {"x1": 2, "x2": 1}, {"y": 5}),
    )


def e3f():
    # float 无解宇宙（0079 §1.3 冻结）：三点不共线。
    return (
        Evidence("h4f", "history", {"x": 0.5}, {"y": 2.5, "z": 5.0}),
        Evidence("c4f", "counterexample", {"x": 1.5}, {"y": 4.25, "z": 8.5}),
        Evidence("c5f", "counterexample", {"x": 2.5}, {"y": 4.5, "z": 9.0}),
    )


def e7f():
    # float 有解宇宙（0079 §1.3 冻结）：两点确定 y=1.75x+1.625。
    return (
        Evidence("h7f", "history", {"x": 0.5}, {"y": 2.5, "z": 5.0}),
        Evidence("c7f", "counterexample", {"x": 1.5}, {"y": 4.25, "z": 8.5}),
    )


def e11():
    # 更长链无解宇宙（0079 §1.4 冻结）。
    return (
        Evidence("h11", "history", {"x": 1}, {"y": 3, "z": 4, "w": 5}),
        Evidence("c11a", "counterexample", {"x": 2}, {"y": 5, "z": 6, "w": 7}),
        Evidence("c11b", "counterexample", {"x": 4}, {"y": 6, "z": 7, "w": 8}),
    )


def e12():
    # 更长链有解宇宙（0079 §1.4 冻结）：两点确定 y=2x+1。
    return (
        Evidence("h12", "history", {"x": 1}, {"y": 3, "z": 4, "w": 5}),
        Evidence("c12", "counterexample", {"x": 2}, {"y": 5, "z": 6, "w": 7}),
    )


def run(current, ev, pr, config):
    return self_modify_once(
        current,
        ev,
        pr,
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=config,
    )


def replay(trace, trusted, ev, pr, config):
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
        validation_config=config,
        expected_head_hash=trace.event_log.head_hash,
    )


def chain(start, ev, pr, config, rounds):
    """链式调用：每轮输入＝前轮 final_graph（0034 链式先例）。"""
    results = []
    current = start
    for _ in range(rounds):
        trace = run(current, ev, pr, config)
        results.append(trace)
        current = trace.final_graph
    return results


def test_q5e_s1m_v8_e9_absorbing_state_five_rounds():
    # S1m（不振荡·V8+E9+p9 链式 5 轮吸收态）：每轮 no_valid_candidate、
    # 恰 1 候选 affine_fit 死于单调保护、final 与 original 逐字节相等。
    original = v8_graph()
    original_json = original.to_json()
    original_hash = original.content_hash()
    assert original.to_json() == original_json  # 输入图零就地修改基线

    rounds = chain(original, e9(), P9, MV_CONFIG, 5)
    assert len(rounds) == 5
    for trace in rounds:
        assert trace.status == "no_valid_candidate"
        assert [event.kind for event in trace.event_log.events] == [
            "detect", "propose", "validate", "no_valid_candidate"
        ]
        assert len(trace.candidates) == 1
        assert trace.candidates[0].candidate_id == "affine_fit"
        assert trace.candidates[0].body == FIT_BODY
        assert trace.validations[0].passed is False
        # c9b 覆盖回归被单调保护拦截（gates[1]=G2 explanatory_power）。
        assert trace.validations[0].gates[1].reason == (
            "covered_counterexample_regressed"
        )
        # 吸收态：final 与 original JSON/hash 逐字节相等（hash 序列恒定）。
        assert trace.final_graph.to_json() == original_json
        assert trace.final_graph.content_hash() == original_hash
        assert trace.final_graph.node("y").body == MULTIVAR_BODY
        assert trace.final_graph.node("propose").meta == V8_META
    assert original.to_json() == original_json
    assert original.content_hash() == original_hash

    # 抽 R1/R5：二次构造与独立受信 replay 零漂移（第 5 轮输入仍==original）。
    r1 = run(v8_graph(), e9(), P9, MV_CONFIG)
    assert r1.to_json() == rounds[0].to_json()
    assert replay(r1, v8_graph(), e9(), P9, MV_CONFIG).to_json() == r1.to_json()
    r5 = run(rounds[-1].final_graph, e9(), P9, MV_CONFIG)
    assert r5.to_json() == rounds[-1].to_json()
    assert replay(r5, v8_graph(), e9(), P9, MV_CONFIG).to_json() == r5.to_json()


def test_q5e_s2m_v8_e10_fixed_point_five_rounds():
    # S2m（可停·V8+E10+p10 不动点）：R1 applied 到解 F、R2-R5 no_gap。
    original = v8_graph()
    original_json = original.to_json()

    r1 = run(original, e10(), P10, MV_CONFIG)
    assert r1.status == "applied"
    assert len(r1.gaps) == 1
    assert r1.gaps[0].evidence_id == "c10" and r1.gaps[0].target == "y"
    assert r1.gaps[0].actual == {"y": 4}
    assert r1.gaps[0].expected == {"y": 5}
    assert len(r1.candidates) == 1
    assert r1.candidates[0].candidate_id == "affine_fit"
    assert r1.candidates[0].body == FIT_BODY
    assert [event.kind for event in r1.event_log.events] == [
        "detect", "propose", "validate", "apply"
    ]
    assert r1.final_graph.node("y").body == FIT_BODY
    assert r1.final_graph.node("propose").meta == V8_META
    assert original.to_json() == original_json

    fixed = r1.final_graph
    fixed_json = fixed.to_json()
    fixed_hash = fixed.content_hash()
    rounds = chain(fixed, e10(), P10, MV_CONFIG, 4)
    assert len(rounds) == 4
    for trace in rounds:
        assert trace.status == "no_gap"
        assert trace.gaps == () and trace.candidates == () and trace.validations == ()
        assert [event.kind for event in trace.event_log.events] == ["detect", "no_gap"]
        # 不动点：final 与 R1.final JSON/hash 相等。
        assert trace.final_graph.to_json() == fixed_json
        assert trace.final_graph.content_hash() == fixed_hash
        assert trace.final_graph.node("y").body == FIT_BODY

    # 抽 R1/R2：二次构造与独立受信 replay 零漂移。
    r1_second = run(v8_graph(), e10(), P10, MV_CONFIG)
    assert r1_second.to_json() == r1.to_json()
    assert replay(r1, v8_graph(), e10(), P10, MV_CONFIG).to_json() == r1.to_json()
    r2 = run(fixed, e10(), P10, MV_CONFIG)
    assert r2.to_json() == rounds[0].to_json()
    assert replay(r2, fixed, e10(), P10, MV_CONFIG).to_json() == r2.to_json()


def test_q5e_s3m_v7_e9_period2_oscillation_five_rounds():
    # 0889 P-2 范围闭合更新（0888 §4.2 #3）：函数名保留以稳定 test id，语义已变。
    # 旧断言：五轮 applied、体序列 [F,O,F,O,F]、hash A/B/A/B/A（判别核心声明）。
    # 新语义：c9b(x1=1,x2=2) 已被 y=x1+2*x2 覆盖(5)；唯一候选 affine_fit 体
    #   y=2*x1+x2 在该点取 4≠5 ⇒ 被无条件拒（多变量装置只产 1 个候选）。
    # 复核实测：候选 all_exact=False ⇒ B 类。五轮全 no_valid_candidate、图恒定。
    # 判别力损失登记：S1m↔S3m 差分不可恢复（0888 §5.4）。v7/v8 走
    #   multivariable_target_enabled，与 affine 互斥（interface.py:64-65），
    #   故不能照搬 h1c1 型迁移构造；替代见证＝test_p2_monotonic_flag_noop.py。
    #   详见 docs/0889 §4/§5。
    original = v7_graph()
    original_json = original.to_json()
    original_hash = original.content_hash()

    rounds = chain(original, e9(), P9, MV_CONFIG, 5)
    assert len(rounds) == 5
    for trace in rounds:
        assert trace.status == "no_valid_candidate"
        assert [event.kind for event in trace.event_log.events] == [
            "detect", "propose", "validate", "no_valid_candidate"
        ]
        assert [item.candidate_id for item in trace.candidates] == ["affine_fit"]
        assert trace.candidates[0].body == FIT_BODY
        assert [report.passed for report in trace.validations] == [False]
        assert trace.validations[0].gates[1].reason == (
            "covered_counterexample_regressed"
        )
        assert trace.final_graph.node("y").body == MULTIVAR_BODY
        assert trace.final_graph.node("propose").meta == V7_META
        assert trace.final_graph.to_json() == original_json
        assert trace.final_graph.content_hash() == original_hash
    hashes = [trace.final_graph.content_hash() for trace in rounds]
    assert hashes == [original_hash] * 5
    # R1 gap c9a 冻结值保留（V-3 实测确认）。
    assert rounds[0].gaps[0].evidence_id == "c9a"
    assert rounds[0].gaps[0].actual == {"y": 4}
    assert rounds[0].gaps[0].expected == {"y": 5}
    # R2 输入图与 R1 相同 ⇒ gap 与 R1 逐字节相同（实测；原 c9b 读数不再可达）。
    assert rounds[1].gaps[0].to_json() == rounds[0].gaps[0].to_json()
    assert original.to_json() == original_json
    # 抽 R1：二次构造与独立受信 replay 零漂移。
    r1_second = run(v7_graph(), e9(), P9, MV_CONFIG)
    assert r1_second.to_json() == rounds[0].to_json()
    assert replay(
        rounds[0], v7_graph(), e9(), P9, MV_CONFIG
    ).to_json() == rounds[0].to_json()


def test_q5e_s1f_v6_e3f_absorbing_state_five_rounds():
    # S1f（v6+E3f+p5f 5 轮吸收态，零生产修改）：双候选均死于单调保护。
    original = v6_float_graph()
    original_json = original.to_json()
    original_hash = original.content_hash()

    rounds = chain(original, e3f(), P5F, DEFAULT_CONFIG, 5)
    assert len(rounds) == 5
    for trace in rounds:
        assert trace.status == "no_valid_candidate"
        assert [event.kind for event in trace.event_log.events] == [
            "detect", "propose", "validate", "validate", "no_valid_candidate"
        ]
        assert [item.candidate_id for item in trace.candidates] == [
            "affine_fit", "counterexample_offset"
        ]
        # offset 体 2.75 使 c5f 5.25≠4.5 回归；affine 体使 c5f 6.0≠4.5 回归。
        assert trace.candidates[0].body == AFFINEF_BODY
        assert trace.candidates[1].body == OFFSET275_BODY
        assert [report.passed for report in trace.validations] == [False, False]
        report_by_id = {
            item.candidate_id: report
            for item, report in zip(trace.candidates, trace.validations)
        }
        assert report_by_id["affine_fit"].gates[1].reason == (
            "covered_counterexample_regressed"
        )
        assert report_by_id["counterexample_offset"].gates[1].reason == (
            "covered_counterexample_regressed"
        )
        assert trace.final_graph.to_json() == original_json
        assert trace.final_graph.content_hash() == original_hash
        assert trace.final_graph.node("y").body == INTERCEPT_BODY
        assert trace.final_graph.node("propose").meta == V6_META
    assert original.to_json() == original_json

    # 抽 R1/R5：二次构造与独立受信 replay 零漂移。
    r1 = run(v6_float_graph(), e3f(), P5F, DEFAULT_CONFIG)
    assert r1.to_json() == rounds[0].to_json()
    assert replay(
        r1, v6_float_graph(), e3f(), P5F, DEFAULT_CONFIG
    ).to_json() == r1.to_json()
    r5 = run(rounds[-1].final_graph, e3f(), P5F, DEFAULT_CONFIG)
    assert r5.to_json() == rounds[-1].to_json()
    assert replay(
        r5, v6_float_graph(), e3f(), P5F, DEFAULT_CONFIG
    ).to_json() == r5.to_json()


def test_q5e_s2f_v6_e7f_fixed_point_five_rounds():
    # S2f（v6+E7f+p7f 不动点，零生产修改）：R1 applied 到 AFFINEf、
    # offset 死 history_coverage_regressed（h7f 3.25≠2.5）、R2-R5 no_gap。
    original = v6_float_graph()
    original_json = original.to_json()

    r1 = run(original, e7f(), P7F, DEFAULT_CONFIG)
    assert r1.status == "applied"
    assert [item.candidate_id for item in r1.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    assert [report.passed for report in r1.validations] == [True, False]
    report_by_id = {
        item.candidate_id: report
        for item, report in zip(r1.candidates, r1.validations)
    }
    assert report_by_id["counterexample_offset"].gates[1].reason == (
        "history_coverage_regressed"
    )
    assert [event.kind for event in r1.event_log.events] == [
        "detect", "propose", "validate", "validate", "apply"
    ]
    assert r1.final_graph.node("y").body == AFFINEF_BODY
    assert original.to_json() == original_json

    fixed = r1.final_graph
    fixed_json = fixed.to_json()
    fixed_hash = fixed.content_hash()
    rounds = chain(fixed, e7f(), P7F, DEFAULT_CONFIG, 4)
    assert len(rounds) == 4
    for trace in rounds:
        assert trace.status == "no_gap"
        assert [event.kind for event in trace.event_log.events] == ["detect", "no_gap"]
        assert trace.final_graph.to_json() == fixed_json
        assert trace.final_graph.content_hash() == fixed_hash
        assert trace.final_graph.node("y").body == AFFINEF_BODY

    # 抽 R1/R2：二次构造与独立受信 replay 零漂移。
    r1_second = run(v6_float_graph(), e7f(), P7F, DEFAULT_CONFIG)
    assert r1_second.to_json() == r1.to_json()
    assert replay(
        r1, v6_float_graph(), e7f(), P7F, DEFAULT_CONFIG
    ).to_json() == r1.to_json()
    r2 = run(fixed, e7f(), P7F, DEFAULT_CONFIG)
    assert r2.to_json() == rounds[0].to_json()
    assert replay(r2, fixed, e7f(), P7F, DEFAULT_CONFIG).to_json() == r2.to_json()


def test_q5e_s3f_v5_e3f_period2_oscillation_five_rounds():
    # 0889 P-2 范围闭合更新（0888 §4.2 #4）：函数名保留以稳定 test id，语义已变。
    # 旧断言：五轮 applied、体序列 [AFFINEf,UNITf,…]、hash A/B/A/B/A。
    # 新语义：c5f(x=2.5) 已被 y=x+2 覆盖(4.5/9.0)；affine_fit(1.75x+1.625) 在该点
    #   取 6.0/12.0、counterexample_offset(x+2.75) 在 h4f(x=0.5) 取 3.25/6.5≠2.5/5.0
    #   ⇒ 双候选均被无条件拒。复核实测 all_exact=False ⇒ B 类。
    # 浮点特殊性登记：本项走 _evidence_scalar_equal 浮点分支（validate.py:205-212，
    #   含 ±0 符号处理），P-2 未改该函数，浮点比较语义不变，失败纯由编辑 1 引起。
    # 判别力损失登记：浮点域上的振荡负对照消失，S1f↔S3f 差分不可恢复。
    #   替代见证＝test_p2_monotonic_flag_noop.py。详见 docs/0889 §4/§5。
    original = v5_float_graph()
    original_json = original.to_json()
    original_hash = original.content_hash()

    rounds = chain(original, e3f(), P5F, DEFAULT_CONFIG, 5)
    assert len(rounds) == 5
    for trace in rounds:
        assert trace.status == "no_valid_candidate"
        assert [event.kind for event in trace.event_log.events] == [
            "detect", "propose", "validate", "validate", "no_valid_candidate"
        ]
        assert [item.candidate_id for item in trace.candidates] == [
            "affine_fit", "counterexample_offset"
        ]
        assert trace.candidates[0].body == AFFINEF_BODY
        assert trace.candidates[1].body == OFFSET275_BODY
        assert [report.passed for report in trace.validations] == [False, False]
        for report in trace.validations:
            assert report.gates[1].reason == "covered_counterexample_regressed"
        assert trace.final_graph.node("y").body == INTERCEPT_BODY
        assert trace.final_graph.node("propose").meta == V5_META
        assert trace.final_graph.to_json() == original_json
        assert trace.final_graph.content_hash() == original_hash
    hashes = [trace.final_graph.content_hash() for trace in rounds]
    assert hashes == [original_hash] * 5
    # R1 gap c4f 冻结值保留（V-3 实测确认）。
    assert rounds[0].gaps[0].evidence_id == "c4f"
    assert rounds[0].gaps[0].actual == {"y": 3.5, "z": 7.0}
    assert rounds[0].gaps[0].expected == {"y": 4.25, "z": 8.5}
    # R2 输入图与 R1 相同 ⇒ gap 与 R1 逐字节相同（实测；原 c5f 读数不再可达）。
    assert rounds[1].gaps[0].to_json() == rounds[0].gaps[0].to_json()
    assert original.to_json() == original_json
    # 抽 R1：二次构造与独立受信 replay 零漂移。
    r1_second = run(v5_float_graph(), e3f(), P5F, DEFAULT_CONFIG)
    assert r1_second.to_json() == rounds[0].to_json()
    assert replay(
        rounds[0], v5_float_graph(), e3f(), P5F, DEFAULT_CONFIG
    ).to_json() == rounds[0].to_json()


def test_q5e_s1c_v6_e11_absorbing_state_five_rounds():
    # S1c（v6+E11+p11 5 轮吸收态，零生产修改，自定义预算 14/5/4）：
    # offset 体 x+3 使 c11b 7/8/9≠6/7/8 回归；affine 体使 c11b 9/10/11 回归。
    original = v6_chain_graph()
    original_json = original.to_json()
    original_hash = original.content_hash()

    rounds = chain(original, e11(), P11, CHAIN_CONFIG, 5)
    assert len(rounds) == 5
    for trace in rounds:
        assert trace.status == "no_valid_candidate"
        assert [event.kind for event in trace.event_log.events] == [
            "detect", "propose", "validate", "validate", "no_valid_candidate"
        ]
        assert [item.candidate_id for item in trace.candidates] == [
            "affine_fit", "counterexample_offset"
        ]
        assert trace.candidates[0].body == AFFINEC_BODY
        assert trace.candidates[1].body == OFFSET3_BODY
        assert [report.passed for report in trace.validations] == [False, False]
        report_by_id = {
            item.candidate_id: report
            for item, report in zip(trace.candidates, trace.validations)
        }
        assert report_by_id["affine_fit"].gates[1].reason == (
            "covered_counterexample_regressed"
        )
        assert report_by_id["counterexample_offset"].gates[1].reason == (
            "covered_counterexample_regressed"
        )
        assert trace.final_graph.to_json() == original_json
        assert trace.final_graph.content_hash() == original_hash
        assert trace.final_graph.node("y").body == Op("add", (Var("x"), Lit(2)))
        assert trace.final_graph.node("propose").meta == V6_META
    assert original.to_json() == original_json

    # 抽 R1/R5：二次构造与独立受信 replay 零漂移。
    r1 = run(v6_chain_graph(), e11(), P11, CHAIN_CONFIG)
    assert r1.to_json() == rounds[0].to_json()
    assert replay(
        r1, v6_chain_graph(), e11(), P11, CHAIN_CONFIG
    ).to_json() == r1.to_json()
    r5 = run(rounds[-1].final_graph, e11(), P11, CHAIN_CONFIG)
    assert r5.to_json() == rounds[-1].to_json()
    assert replay(
        r5, v6_chain_graph(), e11(), P11, CHAIN_CONFIG
    ).to_json() == r5.to_json()


def test_q5e_s2c_v6_e12_fixed_point_five_rounds():
    # S2c（v6+E12+p12 不动点，零生产修改，自定义预算 14/5/4）：R1 applied
    # 到 AFFINEc、offset 死 history_coverage_regressed（h12 4/5/6≠3/4/5）。
    original = v6_chain_graph()
    original_json = original.to_json()

    r1 = run(original, e12(), P12, CHAIN_CONFIG)
    assert r1.status == "applied"
    assert [item.candidate_id for item in r1.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    assert [report.passed for report in r1.validations] == [True, False]
    report_by_id = {
        item.candidate_id: report
        for item, report in zip(r1.candidates, r1.validations)
    }
    assert report_by_id["counterexample_offset"].gates[1].reason == (
        "history_coverage_regressed"
    )
    assert [event.kind for event in r1.event_log.events] == [
        "detect", "propose", "validate", "validate", "apply"
    ]
    assert r1.final_graph.node("y").body == AFFINEC_BODY
    assert original.to_json() == original_json

    fixed = r1.final_graph
    fixed_json = fixed.to_json()
    fixed_hash = fixed.content_hash()
    rounds = chain(fixed, e12(), P12, CHAIN_CONFIG, 4)
    assert len(rounds) == 4
    for trace in rounds:
        assert trace.status == "no_gap"
        assert [event.kind for event in trace.event_log.events] == ["detect", "no_gap"]
        assert trace.final_graph.to_json() == fixed_json
        assert trace.final_graph.content_hash() == fixed_hash
        assert trace.final_graph.node("y").body == AFFINEC_BODY

    # 抽 R1/R2：二次构造与独立受信 replay 零漂移。
    r1_second = run(v6_chain_graph(), e12(), P12, CHAIN_CONFIG)
    assert r1_second.to_json() == r1.to_json()
    assert replay(
        r1, v6_chain_graph(), e12(), P12, CHAIN_CONFIG
    ).to_json() == r1.to_json()
    r2 = run(fixed, e12(), P12, CHAIN_CONFIG)
    assert r2.to_json() == rounds[0].to_json()
    assert replay(r2, fixed, e12(), P12, CHAIN_CONFIG).to_json() == r2.to_json()


def test_q5e_s3c_v5_e11_period2_oscillation_five_rounds():
    # 0889 P-2 范围闭合更新（0888 §4.2 #5）：函数名保留以稳定 test id，语义已变。
    # 旧断言：五轮 applied、体序列 [AFFINEc,UNITc,…]、hash A/B/A/B/A。
    # 新语义：c11b(x=4) 已被链覆盖(y6/z7/w8)；affine_fit((x*2)+1) 取 y9/z10/w11、
    #   counterexample_offset(x+3) 在 h11(x=1) 取 y4/z5/w6≠3/4/5 ⇒ 双候选均被拒。
    # 复核实测：两候选 all_exact=False ⇒ B 类。自定义预算 CHAIN_CONFIG 保持不动。
    # 判别力损失登记：三变量长链域上的振荡负对照消失，S1c↔S3c 差分不可恢复。
    #   替代见证＝test_p2_monotonic_flag_noop.py。详见 docs/0889 §4/§5。
    original = v5_chain_graph()
    original_json = original.to_json()
    original_hash = original.content_hash()

    rounds = chain(original, e11(), P11, CHAIN_CONFIG, 5)
    assert len(rounds) == 5
    for trace in rounds:
        assert trace.status == "no_valid_candidate"
        assert [event.kind for event in trace.event_log.events] == [
            "detect", "propose", "validate", "validate", "no_valid_candidate"
        ]
        assert [item.candidate_id for item in trace.candidates] == [
            "affine_fit", "counterexample_offset"
        ]
        assert trace.candidates[0].body == AFFINEC_BODY
        assert trace.candidates[1].body == OFFSET3_BODY
        assert [report.passed for report in trace.validations] == [False, False]
        for report in trace.validations:
            assert report.gates[1].reason == "covered_counterexample_regressed"
        assert trace.final_graph.node("y").body == INTERCEPT_BODY
        assert trace.final_graph.node("propose").meta == V5_META
        assert trace.final_graph.to_json() == original_json
        assert trace.final_graph.content_hash() == original_hash
    hashes = [trace.final_graph.content_hash() for trace in rounds]
    assert hashes == [original_hash] * 5
    # R1 gap c11a 冻结值保留并补精确读数（V-3 实测确认）。
    assert rounds[0].gaps[0].evidence_id == "c11a"
    assert rounds[0].gaps[0].actual == {"y": 4, "z": 5, "w": 6}
    assert rounds[0].gaps[0].expected == {"y": 5, "z": 6, "w": 7}
    # R2 输入图与 R1 相同 ⇒ gap 与 R1 逐字节相同（实测；原 c11b 读数不再可达）。
    assert rounds[1].gaps[0].to_json() == rounds[0].gaps[0].to_json()
    assert original.to_json() == original_json
    # 抽 R1：二次构造与独立受信 replay 零漂移。
    r1_second = run(v5_chain_graph(), e11(), P11, CHAIN_CONFIG)
    assert r1_second.to_json() == rounds[0].to_json()
    assert replay(
        rounds[0], v5_chain_graph(), e11(), P11, CHAIN_CONFIG
    ).to_json() == rounds[0].to_json()


def _all_scenario_statuses():
    """S1m-S3c 九场景全部 45 轮 status 收集（0079 §3 S5 冻结）。"""
    statuses = []
    # S1m：V8+E9 5 轮吸收态。
    statuses.extend(
        trace.status for trace in chain(v8_graph(), e9(), P9, MV_CONFIG, 5)
    )
    # S2m：V8+E10 R1 applied + 4 轮 no_gap。
    r1 = run(v8_graph(), e10(), P10, MV_CONFIG)
    statuses.append(r1.status)
    statuses.extend(
        trace.status for trace in chain(r1.final_graph, e10(), P10, MV_CONFIG, 4)
    )
    # S3m：V7+E9 5 轮振荡。
    statuses.extend(
        trace.status for trace in chain(v7_graph(), e9(), P9, MV_CONFIG, 5)
    )
    # S1f：v6+E3f 5 轮吸收态。
    statuses.extend(
        trace.status for trace in chain(v6_float_graph(), e3f(), P5F, DEFAULT_CONFIG, 5)
    )
    # S2f：v6+E7f R1 applied + 4 轮 no_gap。
    r1 = run(v6_float_graph(), e7f(), P7F, DEFAULT_CONFIG)
    statuses.append(r1.status)
    statuses.extend(
        trace.status for trace in chain(r1.final_graph, e7f(), P7F, DEFAULT_CONFIG, 4)
    )
    # S3f：v5+E3f 5 轮振荡。
    statuses.extend(
        trace.status for trace in chain(v5_float_graph(), e3f(), P5F, DEFAULT_CONFIG, 5)
    )
    # S1c：v6+E11 5 轮吸收态。
    statuses.extend(
        trace.status for trace in chain(v6_chain_graph(), e11(), P11, CHAIN_CONFIG, 5)
    )
    # S2c：v6+E12 R1 applied + 4 轮 no_gap。
    r1 = run(v6_chain_graph(), e12(), P12, CHAIN_CONFIG)
    statuses.append(r1.status)
    statuses.extend(
        trace.status for trace in chain(r1.final_graph, e12(), P12, CHAIN_CONFIG, 4)
    )
    # S3c：v5+E11 5 轮振荡。
    statuses.extend(
        trace.status for trace in chain(v5_chain_graph(), e11(), P11, CHAIN_CONFIG, 5)
    )
    return statuses


def test_q5e_s5_terminal_states_and_disabled_control():
    # S5（可停·终态枚举）：九场景全部 9x5=45 轮 status ∈ 六终态集。
    statuses = _all_scenario_statuses()
    assert len(statuses) == 45
    assert all(status in TERMINAL_STATES for status in statuses)

    # NC3（默认关闭）：V8+E9+p9+enabled=False -> disabled、恰 1 事件、图不变。
    original = v8_graph()
    original_json = original.to_json()
    original_hash = original.content_hash()
    trace = self_modify_once(
        original,
        e9(),
        P9,
        enabled=False,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=MV_CONFIG,
    )
    assert trace.status == "disabled"
    assert [event.kind for event in trace.event_log.events] == [
        "self_modify_disabled"
    ]
    assert trace.final_graph.to_json() == original_json
    assert trace.final_graph.content_hash() == original_hash
    assert original.to_json() == original_json


def test_q5e_nc1_flag_off_propose_failed():
    # NC1（旗标关闭负对照）：M9 图 + v6 旗标安装（无 multivariable）+ E9+p9
    # -> propose_failed、error 精确"仅支持单输入目标"（0043 修复后带 trace）。
    graph = install_executable_propose_interface(
        multivar_graph(),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )
    graph_json = graph.to_json()
    trace = run(graph, e9(), P9, MV_CONFIG)
    assert trace.status == "propose_failed"
    assert [event.kind for event in trace.event_log.events] == [
        "detect", "propose_failed"
    ]
    assert trace.event_log.events[1].payload["error"] == (
        "M1 最小 propose 仅支持单输入目标"
    )
    assert trace.final_graph.to_json() == graph_json


def test_q5e_nc2_singular_det_zero_propose_failed():
    # NC2（奇异负对照）：V8 + h9s/c9s（det = 1*2-2*1 = 0 奇异）
    # -> propose_failed、error 精确"两点线性相关"。
    ev = (
        Evidence("h9s", "history", {"x1": 1, "x2": 1}, {"y": 3}),
        Evidence("c9s", "counterexample", {"x1": 2, "x2": 2}, {"y": 7}),
    )
    graph = v8_graph()
    graph_json = graph.to_json()
    trace = run(graph, ev, P9, MV_CONFIG)
    assert trace.status == "propose_failed"
    assert [event.kind for event in trace.event_log.events] == [
        "detect", "propose_failed"
    ]
    assert trace.event_log.events[1].payload["error"] == (
        "multivariable_affine_fit 两点线性相关，无法唯一拟合"
    )
    assert trace.final_graph.to_json() == graph_json


def test_q5e_nc5_default_budget_g4_rejection():
    # NC5（预算负载见证）：v6+E12+p12+默认 ValidationConfig() -> no_valid_candidate；
    # offset 死 G2 history_coverage_regressed（G2 先于 G4）、affine 死 G4
    # resource_budget_exceeded（候选图 AST 14 > 11）——自定义预算是负载承担者。
    trace = run(v6_chain_graph(), e12(), P12, ValidationConfig())
    assert trace.status == "no_valid_candidate"
    assert [event.kind for event in trace.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
    report_by_id = {
        item.candidate_id: report
        for item, report in zip(trace.candidates, trace.validations)
    }
    assert report_by_id["counterexample_offset"].gates[1].reason == (
        "history_coverage_regressed"
    )
    assert report_by_id["affine_fit"].gates[3].reason == (
        "resource_budget_exceeded"
    )
