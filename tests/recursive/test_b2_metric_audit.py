"""docs/0074 的 B2 收益度量口径审计：P1 装置演进复现＋P2 多轮稳态摊销。
纲领坐标：Q1/L2（B2 NEGATIVE 主边界口径审计；Q7 纪律）。

J1：v6 装置 B2 单轮读数与 0014 v1 逐项相等（5/12/+7 等冻结值）。
J2：总轮数 5 对齐——direct 13 事件 vs 递归 18 事件（+5），稳态每轮两侧
    均 no_gap 恰 2 事件（每轮稳态税＝0），两侧变量投影终态相等。
J3：二次构造与独立受信 replay 零漂移；输入图不可变。

生产代码零修改（0074 §4）；装置复用 0014 B2 冻结值＋0063 链式先例。
"""

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
    variable_projection,
)
from causal_rsi.reason import predict
from causal_rsi.recursive import install_executable_propose_interface

OLD = "counterexample_offset,affine_fit"
NEW = "affine_fit,counterexample_offset"
# loop.py finish() 六终态（0062 §3 S5 冻结；0074 §2 J2 携带）。
TERMINAL_STATES = {
    "disabled", "no_gap", "propose_failed",
    "no_valid_candidate", "rolled_back", "applied",
}


def v6_graph(order=OLD):
    # 0074 §1：B2 场景 y=x+5,z=3y（0014 冻结装置）+ v6 旗标
    # （allow_multiplicative_target+covered_counterexample_monotonic+
    #   affine_target_enabled，0063 V6 旗标组）。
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
    # 0014 冻结值：h2/c2。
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
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash,
    )


def test_b2_p1_v6_single_round_reads_match_0014():
    # J1：v6 装置 B2 场景单轮读数与 0014 v1 冻结读数逐项相等。
    original = v6_graph(OLD)
    original_json = original.to_json()
    original_hash = original.content_hash()

    direct = run(original, rule_flag=False)
    assert direct.status == "applied"
    assert len(direct.event_log.events) == 5
    assert len(direct.validations) == 2
    assert len(direct.candidates) == 2
    assert sum(e.kind == "apply" for e in direct.event_log.events) == 1
    assert direct.final_graph.diff(original)["changed"][0]["nid"] == "y"
    assert direct.final_graph.node("y").body == Op("add", (
        Op("mul", (Var("x"), Lit(2))), Lit(3)
    ))
    assert predict(
        variable_projection(direct.final_graph), {"x": 4}
    ).values == {"x": 4, "y": 11, "z": 33}

    r0 = run(v6_graph(OLD))
    assert r0.status == "applied"
    assert [c.candidate_id for c in r0.candidates] == [
        "counterexample_offset", "affine_fit", "prefer_first_valid_affine_fit"
    ]
    assert [r.passed for r in r0.validations] == [False, True, True]
    assert r0.validations[0].gates[1].reason == "history_coverage_regressed"
    assert len(r0.event_log.events) == 7
    assert sum(e.kind == "apply" for e in r0.event_log.events) == 1
    assert r0.final_graph.diff(v6_graph(OLD))["changed"][0]["nid"] == "propose"
    assert r0.final_graph.node("y") == v6_graph(OLD).node("y")

    trusted_new = CausalIR.from_json(v6_graph(NEW).to_json())
    assert trusted_new.content_hash() == r0.final_graph.content_hash()
    r1 = run(trusted_new)
    assert r1.status == "applied"
    assert [c.candidate_id for c in r1.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    assert [r.passed for r in r1.validations] == [True, False]
    assert [e.kind for e in r1.event_log.events] == [
        "detect", "propose", "validate", "validate", "apply"
    ]
    assert r1.final_graph.diff(trusted_new)["changed"][0]["nid"] == "y"
    assert r1.final_graph.node("y").body == Op("add", (
        Op("mul", (Var("x"), Lit(2))), Lit(3)
    ))
    assert variable_projection(r1.final_graph).to_json() == (
        variable_projection(direct.final_graph).to_json()
    )

    # 0014 §3 冻结开销表逐项：事件 5/12（+7）、validate 2/5（+3）、
    # 候选 2/5（+3）、apply 1/2（+1）。
    assert (len(direct.event_log.events),
            len(r0.event_log.events) + len(r1.event_log.events)) == (5, 12)
    assert (len(direct.validations),
            len(r0.validations) + len(r1.validations)) == (2, 5)
    assert (len(direct.candidates),
            len(r0.candidates) + len(r1.candidates)) == (2, 5)
    assert (sum(e.kind == "apply" for e in direct.event_log.events),
            sum(e.kind == "apply" for t in (r0, r1)
                for e in t.event_log.events)) == (1, 2)

    # J3：二次构造与独立受信 replay 零漂移；输入图不可变。
    assert run(v6_graph(OLD)).to_json() == r0.to_json()
    assert replay(r0, v6_graph(OLD)).to_json() == r0.to_json()
    assert run(v6_graph(NEW)).to_json() == r1.to_json()
    assert replay(r1, v6_graph(NEW)).to_json() == r1.to_json()
    assert run(v6_graph(OLD), rule_flag=False).to_json() == direct.to_json()
    assert original.to_json() == original_json
    assert original.content_hash() == original_hash


def test_b2_p2_five_round_steady_state_amortization():
    # J2：总轮数对齐 5——direct 1 落地+4 稳态 vs 递归 2 落地+3 稳态。
    # direct 路径（rule_flag=False，0014 direct M1 定义）。
    direct_rounds = []
    current = v6_graph(OLD)
    for _ in range(5):
        trace = run(current, rule_flag=False)
        direct_rounds.append(trace)
        current = trace.final_graph
    assert [t.status for t in direct_rounds] == ["applied"] + ["no_gap"] * 4
    assert len(direct_rounds[0].event_log.events) == 5
    for trace in direct_rounds[1:]:
        assert [e.kind for e in trace.event_log.events] == ["detect", "no_gap"]
    direct_total = sum(len(t.event_log.events) for t in direct_rounds)

    # 递归路径（0063 链式先例：每轮输入＝前轮 final_graph）。
    recursive_rounds = []
    current = v6_graph(OLD)
    for _ in range(5):
        trace = run(current)
        recursive_rounds.append(trace)
        current = trace.final_graph
    assert [t.status for t in recursive_rounds] == [
        "applied", "applied", "no_gap", "no_gap", "no_gap"
    ]
    assert len(recursive_rounds[0].event_log.events) == 7
    assert len(recursive_rounds[1].event_log.events) == 5
    for trace in recursive_rounds[2:]:
        assert [e.kind for e in trace.event_log.events] == ["detect", "no_gap"]
    recursive_total = sum(len(t.event_log.events) for t in recursive_rounds)

    # P2 冻结推演（0074 §2 J2）：direct 13 vs 递归 18，总差 +5。
    assert (direct_total, recursive_total,
            recursive_total - direct_total) == (13, 18, 5)
    # 稳态每轮税＝0：两侧稳态轮均恰 2 事件（上面逐轮断言已冻结）。
    # 所有轮 status ∈ 六终态集。
    assert all(
        t.status in TERMINAL_STATES
        for t in direct_rounds + recursive_rounds
    )
    # 两侧第 5 轮后变量投影 JSON/hash 完全相等。
    d_proj = variable_projection(direct_rounds[-1].final_graph)
    r_proj = variable_projection(recursive_rounds[-1].final_graph)
    assert d_proj.to_json() == r_proj.to_json()
    assert d_proj.content_hash() == r_proj.content_hash()
    # 稳态不动点：direct 第 2 轮起 final 恒定；递归第 3 轮起 final 恒定。
    for trace in direct_rounds[1:]:
        assert trace.final_graph.to_json() == (
            direct_rounds[1].final_graph.to_json()
        )
    for trace in recursive_rounds[2:]:
        assert trace.final_graph.to_json() == (
            recursive_rounds[2].final_graph.to_json()
        )
