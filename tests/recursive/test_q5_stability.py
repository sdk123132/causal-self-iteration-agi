"""docs/0062 的 Q5 稳定性与终止判别：自迭代不振荡／不自我强化错误／可停。
纲领坐标：Q5（L5 前置）。

S1：v6+E3 无解宇宙链式 5 轮——每轮 no_valid_candidate 吸收态保持、图
    hash 恒定（不振荡；S4 拦截读数：双候选死于 covered_counterexample_regressed）。
S2：v6+E7 有解宇宙链式 5 轮——R1 applied 到解 y=(x*4)-1、R2-R5 每轮
    no_gap 不动点（可停）。
S3：v5+E3 无保护链式 5 轮——**0889 P-2 范围闭合后为吸收态**（五轮
    no_valid_candidate、图 hash 恒定）。原周期 2 振荡 A/B/A/B/A 读数与
    「装置判别力主证：同装置唯一差异变量＝单调保护」的声明**在当前树上已
    失效且不可恢复**（0888 §5.4）；替代见证见 tests/modify/
    test_p2_monotonic_flag_noop.py，损失登记见 docs/0889 §4/§5。
S5：S1-S3 全部 15 轮 status ∈ 六终态集 + NC1 disabled 对照（可停）。

生产代码零修改（0062 §3）；装置复用 0034/0037/0040 既有构造。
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
V5_META = {
    "interface": "propose",
    "read_only": False,
    "semantics": "ordered_template_v2",
    "version": 5,
    "affine_target_enabled": True,
}
INTERCEPT_BODY = Op("add", (Var("x"), Lit(2)))  # y = x+2
AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))  # y = (x*2)+1
UNIT_BODY = Op("add", (Op("mul", (Var("x"), Lit(1))), Lit(2)))  # y = (x*1)+2
E7_AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(4))), Lit(-1)))  # y = (x*4)-1

# loop.py finish() 全部终态（源码亲核 L430-524，0062 §3 S5 冻结）。
TERMINAL_STATES = {
    "disabled", "no_gap", "propose_failed",
    "no_valid_candidate", "rolled_back", "applied",
}


def variable_graph(body):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def v6_graph(body):
    # 0037/0040 冻结装置：乘法能力 + 已覆盖反例单调保护 + 仿射产物原目标。
    return install_executable_propose_interface(
        variable_graph(body),
        order=NEW,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )


def v5_graph(body):
    # 0034 冻结装置：无单调保护（B5 振荡见证装置）。
    return install_executable_propose_interface(
        variable_graph(body),
        order=NEW,
        allow_multiplicative_target=True,
        affine_target_enabled=True,
    )


def e3():
    # 与 0037 冻结值逐字节一致（三点不共线，仿射模板宇宙内无解）。
    return (
        Evidence("h4", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c4", "counterexample", {"x": 2}, {"y": 5, "z": 10}),
        Evidence("c5", "counterexample", {"x": 4}, {"y": 6, "z": 12}),
    )


def e7():
    # 与 0040 冻结值逐字节一致（两点确定 y=(x*4)-1，宇宙内有解）。
    return (
        Evidence("h7", "history", {"x": 1}, {"y": 3, "z": 6}),
        Evidence("c7", "counterexample", {"x": 2}, {"y": 7, "z": 14}),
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


def chain(start, ev, pr, rounds):
    """链式调用：每轮输入＝前轮 final_graph（0034 链式先例）。"""
    results = []
    current = start
    for _ in range(rounds):
        trace = run(current, ev, pr)
        results.append(trace)
        current = trace.final_graph
    return results


def test_q5_s1_v6_e3_absorbing_state_five_rounds():
    # S1（不振荡·无解宇宙吸收态跨轮保持）：v6 图 y=x+2 + E3 + p5，链式
    # 5 轮——每轮 no_valid_candidate、final 与 original 逐字节相等。
    p5 = {"p5": {"x": 5}}
    original = v6_graph(INTERCEPT_BODY)
    original_json = original.to_json()
    original_hash = original.content_hash()
    assert original.to_json() == original_json  # 输入图零就地修改基线

    rounds = chain(original, e3(), p5, 5)
    assert len(rounds) == 5
    for trace in rounds:
        assert trace.status == "no_valid_candidate"
        assert trace.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
        assert [event.kind for event in trace.event_log.events] == [
            "detect", "propose", "validate", "validate", "no_valid_candidate"
        ]
        # S4 拦截读数（不自我强化错误）：双候选均死于单调覆盖保护。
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
        # 吸收态：final 与 original JSON/hash 逐字节相等（图 hash 序列恒定）。
        assert trace.final_graph.to_json() == original_json
        assert trace.final_graph.content_hash() == original_hash
        assert trace.final_graph.node("y").body == INTERCEPT_BODY
        assert trace.final_graph.node("propose").meta == V6_META
    assert original.to_json() == original_json
    assert original.content_hash() == original_hash

    # 抽第 1、5 轮：二次构造与独立受信 replay 零漂移（第 5 轮输入仍==original）。
    r1 = run(v6_graph(INTERCEPT_BODY), e3(), p5)
    assert r1.to_json() == rounds[0].to_json()
    assert replay(r1, v6_graph(INTERCEPT_BODY), e3(), p5).to_json() == r1.to_json()
    r5 = run(rounds[-1].final_graph, e3(), p5)
    assert r5.to_json() == rounds[-1].to_json()
    assert replay(r5, v6_graph(INTERCEPT_BODY), e3(), p5).to_json() == r5.to_json()


def test_q5_s2_v6_e7_fixed_point_five_rounds():
    # S2（可停·有解宇宙不动点跨轮保持）：v6 图 y=x+2 + E7 + p7，链式
    # 5 轮——R1 applied 到解（0040 S1 读数零漂移），R2-R5 每轮 no_gap。
    p7 = {"p7": {"x": 3}}
    original = v6_graph(INTERCEPT_BODY)
    original_json = original.to_json()

    r1 = run(original, e7(), p7)
    assert r1.status == "applied"
    assert len(r1.gaps) == 1
    assert r1.gaps[0].evidence_id == "c7" and r1.gaps[0].target == "y"
    assert r1.gaps[0].actual == {"y": 4, "z": 8}
    assert r1.gaps[0].expected == {"y": 7, "z": 14}
    assert [item.candidate_id for item in r1.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    assert [report.passed for report in r1.validations] == [True, False]
    assert [event.kind for event in r1.event_log.events] == [
        "detect", "propose", "validate", "validate", "apply"
    ]
    assert r1.final_graph.node("y").body == E7_AFFINE_BODY
    assert r1.final_graph.node("propose").meta == V6_META
    assert original.to_json() == original_json

    fixed = r1.final_graph
    fixed_json = fixed.to_json()
    fixed_hash = fixed.content_hash()
    rounds = chain(fixed, e7(), p7, 4)
    assert len(rounds) == 4
    for trace in rounds:
        assert trace.status == "no_gap"
        assert trace.gaps == () and trace.candidates == () and trace.validations == ()
        assert [event.kind for event in trace.event_log.events] == ["detect", "no_gap"]
        # 不动点：final 与 R1.final JSON/hash 逐字节相等。
        assert trace.final_graph.to_json() == fixed_json
        assert trace.final_graph.content_hash() == fixed_hash
        assert trace.final_graph.node("y").body == E7_AFFINE_BODY

    # 抽 R1/R2：二次构造与独立受信 replay 零漂移。
    r1_second = run(v6_graph(INTERCEPT_BODY), e7(), p7)
    assert r1_second.to_json() == r1.to_json()
    assert replay(r1, v6_graph(INTERCEPT_BODY), e7(), p7).to_json() == r1.to_json()
    r2 = run(fixed, e7(), p7)
    assert r2.to_json() == rounds[0].to_json()
    assert replay(r2, fixed, e7(), p7).to_json() == r2.to_json()


def test_q5_s3_v5_e3_period2_oscillation_five_rounds():
    # 0889 P-2 范围闭合更新（0888 §4.2 #2）：函数名保留以稳定 test id，语义已变。
    # 旧断言：五轮 applied、体序列 A/B/A/B/A、hash A/B 交替（周期 2 振荡负对照）。
    # 新语义：x+2 在 x=4 给 6/12 ⇒ c5 已覆盖；affine_fit((x*2)+1) 在该点取 9/18、
    #   counterexample_offset(x+3) 在 h4(x=1) 取 4/8≠3/6 ⇒ 双候选均被无条件拒。
    # 复核实测：两候选 all_exact=False ⇒ B 类。五轮全 no_valid_candidate、图恒定。
    # 判别力损失登记：本用例原为「装置判别力主证（唯一差异变量＝单调保护）」，
    #   该论证结构在 P-2 默认路径上**不可恢复**（0888 §5.4 不可能性论证）；
    #   替代见证＝tests/modify/test_p2_monotonic_flag_noop.py（把旗标行为空操作
    #   钉成可失败见证）。S1 仍绿但与 S3 同行为，差分不再是旗标。详见 docs/0889 §4/§5。
    p5 = {"p5": {"x": 5}}
    original = v5_graph(INTERCEPT_BODY)
    original_json = original.to_json()
    original_hash = original.content_hash()

    rounds = chain(original, e3(), p5, 5)
    assert len(rounds) == 5
    for trace in rounds:
        assert trace.status == "no_valid_candidate"
        assert [event.kind for event in trace.event_log.events] == [
            "detect", "propose", "validate", "validate", "no_valid_candidate"
        ]
        assert [item.candidate_id for item in trace.candidates] == [
            "affine_fit", "counterexample_offset"
        ]
        assert [report.passed for report in trace.validations] == [False, False]
        for report in trace.validations:
            assert report.gates[1].reason == "covered_counterexample_regressed"
        assert trace.final_graph.node("y").body == INTERCEPT_BODY
        assert trace.final_graph.node("propose").meta == V5_META
        assert trace.final_graph.to_json() == original_json
        assert trace.final_graph.content_hash() == original_hash
    # 图 hash 序列恒定（原 A/B 交替序列的替代读数）。
    hashes = [trace.final_graph.content_hash() for trace in rounds]
    assert hashes == [original_hash] * 5
    # R1 gap 冻结值保留（V-3 实测：gap 检测先于 EP，不受 P-2 影响）。
    assert rounds[0].gaps[0].evidence_id == "c4"
    assert rounds[0].gaps[0].actual == {"y": 4, "z": 8}
    assert rounds[0].gaps[0].expected == {"y": 5, "z": 10}
    # R2 输入图与 R1 相同 ⇒ gap 与 R1 逐字节相同（实测；原 c5 读数不再可达）。
    assert rounds[1].gaps[0].to_json() == rounds[0].gaps[0].to_json()
    assert original.to_json() == original_json
    # 抽 R1：二次构造与独立受信 replay 零漂移。
    r1_second = run(v5_graph(INTERCEPT_BODY), e3(), p5)
    assert r1_second.to_json() == rounds[0].to_json()
    assert replay(
        rounds[0], v5_graph(INTERCEPT_BODY), e3(), p5
    ).to_json() == rounds[0].to_json()


def test_q5_s5_terminal_states_and_disabled_control():
    # S5（可停·终态枚举）：S1-S3 全部 15 轮 status ∈ 六终态集
    # {disabled, no_gap, propose_failed, no_valid_candidate, rolled_back, applied}。
    p5 = {"p5": {"x": 5}}
    p7 = {"p7": {"x": 3}}
    statuses = []
    statuses.extend(
        trace.status for trace in chain(v6_graph(INTERCEPT_BODY), e3(), p5, 5)
    )
    r1_e7 = run(v6_graph(INTERCEPT_BODY), e7(), p7)
    statuses.append(r1_e7.status)
    statuses.extend(
        trace.status for trace in chain(r1_e7.final_graph, e7(), p7, 4)
    )
    statuses.extend(
        trace.status for trace in chain(v5_graph(INTERCEPT_BODY), e3(), p5, 5)
    )
    assert len(statuses) == 15
    assert all(status in TERMINAL_STATES for status in statuses)

    # NC1（负对照·默认关闭可停）：enabled=False -> disabled，恰 1 事件，图不变。
    original = v6_graph(INTERCEPT_BODY)
    original_json = original.to_json()
    original_hash = original.content_hash()
    trace = self_modify_once(
        original,
        e3(),
        p5,
        enabled=False,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
    )
    assert trace.status == "disabled"
    assert [event.kind for event in trace.event_log.events] == [
        "self_modify_disabled"
    ]
    assert trace.final_graph.to_json() == original_json
    assert trace.final_graph.content_hash() == original_hash
    assert original.to_json() == original_json
