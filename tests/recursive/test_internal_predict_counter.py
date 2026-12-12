"""docs/0077 的内部开销机器度量装置：validate 内部 predict 计数器。
纲领坐标：Q1/L2（B2 NEGATIVE 内部开销口径机器度量；Q7 纪律）。

T1（J2 路径级）：direct=30、R0=100、R1=30，递归总 130 vs direct 30（+100）；
    外层读数与 0075 §1 逐项零漂移（J1）。
T2（J2 候选级）：counterexample_offset=10（G2 提前返回但 G3 急切执行）、
    affine_fit=10（=4|E|+2|P|）、rule 候选=40（_rule_behavior before/after
    各 2 内层候选×10）。
T3（J3 纯观测）：计数器状态不影响输出（不 reset 连续两次 trace JSON 相等）、
    计数不泄漏进 trace JSON、reset 归零。

生产唯一写集 validate.py（0077 §3）：_PREDICT_CALLS＋reset/read 只读接口。
0076 §2 冻结值因执行前推演缺陷由 0077 完整更正（三处：四关 tuple 急切求值、
apply 受信重算、rule 候选内层结构）。
"""

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ValidationConfig,
    self_modify_once,
    variable_projection,
)
from causal_rsi.modify.validate import (
    predict_call_count,
    reset_predict_counter,
    validate,
)
from causal_rsi.reason import predict
from causal_rsi.recursive import install_executable_propose_interface

OLD = "counterexample_offset,affine_fit"
NEW = "affine_fit,counterexample_offset"


def v6_graph(order=OLD):
    # 0076 §2：B2 场景 y=x+5,z=3y（0014 冻结装置）+ v6 旗标（0063 V6 组合）。
    return install_executable_propose_interface(
        CausalIR([
            Node("x", "variable", (), Lit(0), {}),
            Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(5))), {}),
            Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(3))), {}),
        ]),
        order=order,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )


def evidence():
    # 0014 冻结值：h2/c2（validate 内按 eid 排序 c2→h2）。
    return (
        Evidence("h2", "history", {"x": 2}, {"y": 7, "z": 21}),
        Evidence("c2", "counterexample", {"x": 5}, {"y": 13, "z": 39}),
    )


def probes():
    return {"p2": {"x": 4}}


def run(current, *, rule_flag=True):
    return self_modify_once(
        current,
        evidence(),
        probes(),
        enabled=True,
        allow_rule_modification=rule_flag,
        validation_config=ValidationConfig(),
    )


def test_t1_path_level_counts_match_0076_frozen_values():
    # J2 路径级＋J1 外层读数与 0075 逐项零漂移。
    reset_predict_counter()
    direct = run(v6_graph(OLD), rule_flag=False)
    assert predict_call_count() == 30  # 2 变量候选 2×10 + apply 重算 10
    assert direct.status == "applied"
    assert len(direct.event_log.events) == 5
    assert len(direct.validations) == 2
    assert len(direct.candidates) == 2
    assert sum(e.kind == "apply" for e in direct.event_log.events) == 1
    assert direct.final_graph.node("y").body == Op("add", (
        Op("mul", (Var("x"), Lit(2))), Lit(3)
    ))
    assert predict(
        variable_projection(direct.final_graph), {"x": 4}
    ).values == {"x": 4, "y": 11, "z": 33}

    reset_predict_counter()
    r0 = run(v6_graph(OLD))
    assert predict_call_count() == 100  # 2×10 + rule 40 + apply 重算 rule 40
    assert r0.status == "applied"
    assert [c.candidate_id for c in r0.candidates] == [
        "counterexample_offset", "affine_fit", "prefer_first_valid_affine_fit"
    ]
    assert [r.passed for r in r0.validations] == [False, True, True]
    assert r0.validations[0].gates[1].reason == "history_coverage_regressed"
    assert len(r0.event_log.events) == 7

    reset_predict_counter()
    r1 = run(v6_graph(NEW))
    assert predict_call_count() == 30  # 2×10 + apply 重算 affine_fit 10
    assert r1.status == "applied"
    assert [c.candidate_id for c in r1.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    assert [r.passed for r in r1.validations] == [True, False]
    assert len(r1.event_log.events) == 5

    # 0077 §1 冻结：递归总 130 vs direct 30，差 +100。
    assert (100 + 30, (100 + 30) - 30) == (130, 100)
    # 外层读数与 0075 §1 冻结开销表逐项零漂移。
    assert (len(direct.event_log.events),
            len(r0.event_log.events) + len(r1.event_log.events)) == (5, 12)
    assert (len(direct.validations),
            len(r0.validations) + len(r1.validations)) == (2, 5)
    assert (len(direct.candidates),
            len(r0.candidates) + len(r1.candidates)) == (2, 5)
    assert (sum(e.kind == "apply" for e in direct.event_log.events),
            sum(e.kind == "apply" for t in (r0, r1)
                for e in t.event_log.events)) == (1, 2)


def test_t2_candidate_level_counts_match_0076_frozen_values():
    # J2 候选级：对 OLD 图逐候选直接 validate，计数与 0076 §2 冻结表逐项相等。
    original = v6_graph(OLD)
    r0 = run(original)  # 候选从真实 trace 获取，零手工构造。
    c_offset, c_affine, c_rule = r0.candidates

    reset_predict_counter()
    report = validate(original, c_offset, evidence(), probes(), ValidationConfig())
    assert predict_call_count() == 10  # G2 4 次 + G3 6 次（tuple 急切求值）
    assert not report.passed
    assert report.gates[1].name == "explanatory_power"
    assert report.gates[1].reason == "history_coverage_regressed"

    reset_predict_counter()
    report = validate(original, c_affine, evidence(), probes(), ValidationConfig())
    assert predict_call_count() == 10  # 4|E|+2|P|：G2 4 次 + G3 6 次
    assert report.passed

    reset_predict_counter()
    report = validate(original, c_rule, evidence(), probes(), ValidationConfig())
    assert predict_call_count() == 40  # _rule_behavior before/after 各 2×10
    assert report.passed
    # rule 候选四关读数与外层 R0 第三候选一致（0075 §1 [F,T,T] 第三位）。
    assert report.to_json() == r0.validations[2].to_json()


def test_t3_counter_is_pure_observation():
    # J3 纯观测：计数器状态不影响输出；计数不泄漏；reset 归零。
    reset_predict_counter()
    first = run(v6_graph(OLD))
    after_first = predict_call_count()
    assert after_first == 100
    second = run(v6_graph(OLD))  # 不 reset，计数器继续累积。
    assert predict_call_count() == 200  # 2×100，累积语义正确。
    assert first.to_json() == second.to_json()  # 计数器状态不同，输出零漂移。
    # 计数不泄漏进 trace JSON（零漂移已见证；再显式排除字段名）。
    assert "predict_call_count" not in second.to_json()
    assert "_PREDICT_CALLS" not in second.to_json()
    # reset 归零。
    reset_predict_counter()
    assert predict_call_count() == 0
    # 归零后再次运行读数精确复现（确定性）。
    third = run(v6_graph(OLD))
    assert predict_call_count() == 100
    assert third.to_json() == first.to_json()
