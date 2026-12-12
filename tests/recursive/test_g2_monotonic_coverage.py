"""docs/0031 的 G2 单调覆盖保护 opt-in 最小判别。纲领坐标：Q2/L2。"""

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
    validate,
)
from causal_rsi.modify.apply import apply_candidate
from causal_rsi.recursive import install_executable_propose_interface

OLD = "counterexample_offset,affine_fit"
NEW = "affine_fit,counterexample_offset"
INTERCEPT_BODY = Op("add", (Var("x"), Lit(2)))
AFFINE_BODY = Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1)))
OFFSET_BODY = Op("add", (Var("x"), Lit(3)))


def variable_graph(body):
    return CausalIR([
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", ("x",), body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])


def g4(body, order):
    # v4 接口：乘法能力 + 已覆盖反例单调保护（0031 §2.1 组合锁定）。
    return install_executable_propose_interface(
        variable_graph(body),
        order=order,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
    )


def g3(body, order):
    # v3 对照图（0030 的 G1/G2 同构造，无单调保护）。
    return install_executable_propose_interface(
        variable_graph(body),
        order=order,
        allow_multiplicative_target=True,
    )


def e3():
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


def run(current, evidence):
    return self_modify_once(
        current,
        evidence,
        probes(),
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
    )


def replay(trace, trusted, evidence):
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )
    return replay_modification(
        restored,
        trusted,
        evidence,
        probes(),
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=True,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash,
    )


def test_v4_blocks_covered_counterexample_regression():
    # 场景 A（G2r：y=x+2，NEW 顺序，v4）：0030 T2 的 c5 回归读数被新关拦截。
    current = g4(INTERCEPT_BODY, NEW)
    current_json = current.to_json()
    current_hash = current.content_hash()
    a = run(current, e3())
    assert a.status == "no_valid_candidate"
    assert a.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
    assert len(a.gaps) == 1
    assert a.gaps[0].evidence_id == "c4" and a.gaps[0].target == "y"
    assert a.gaps[0].actual == {"y": 4, "z": 8}
    assert a.gaps[0].expected == {"y": 5, "z": 10}
    assert [item.candidate_id for item in a.candidates] == [
        "affine_fit", "counterexample_offset"
    ]
    by_id = {
        item.candidate_id: report
        for item, report in zip(a.candidates, a.validations)
    }
    assert [report.passed for report in a.validations] == [False, False]
    # 两候选均死于 c5 回归（eid 序 c4→c5→h4，c5 检查先于 h4，0031 §2.3 自审冻结）。
    assert by_id["affine_fit"].gates[1].reason == "covered_counterexample_regressed"
    assert by_id["counterexample_offset"].gates[1].reason == "covered_counterexample_regressed"
    assert by_id["affine_fit"].gates[0].passed is True
    assert [event.kind for event in a.event_log.events] == [
        "detect", "propose", "validate", "validate", "no_valid_candidate"
    ]
    assert "propose_rule" not in [event.kind for event in a.event_log.events]
    assert not any(event.kind == "apply" for event in a.event_log.events)
    assert a.final_graph.to_json() == current_json
    assert a.final_graph.content_hash() == current_hash
    assert a.final_graph.node("y").body == INTERCEPT_BODY
    assert current.to_json() == current_json and current.content_hash() == current_hash
    # 二次构造与独立受信 replay 零漂移。
    a_second = run(g4(INTERCEPT_BODY, NEW), e3())
    assert a_second.to_json() == a.to_json()
    assert a_second.event_log.head_hash == a.event_log.head_hash
    assert replay(a, g4(INTERCEPT_BODY, NEW), e3()).to_json() == a.to_json()


def test_v4_approved_path_unaffected_without_covered_counterexamples():
    # 场景 C（v4，OLD 顺序，h1/c1）：无已覆盖反例时认可路径与 0029 T1 同构。
    current = g4(INTERCEPT_BODY, OLD)
    current_json = current.to_json()
    current_hash = current.content_hash()
    c = run(current, h1c1())
    assert c.status == "applied"
    assert c.to_dict()["schema"] == "causal-rsi-modification-trace-v2"
    assert len(c.gaps) == 1
    assert c.gaps[0].evidence_id == "c1" and c.gaps[0].target == "y"
    assert c.gaps[0].actual == {"y": 4, "z": 8}
    assert c.gaps[0].expected == {"y": 5, "z": 10}
    by_id = {item.candidate_id: item for item in c.candidates}
    assert [item.candidate_id for item in c.candidates] == [
        "counterexample_offset", "affine_fit", "prefer_first_valid_affine_fit"
    ]
    assert by_id["counterexample_offset"].body == OFFSET_BODY
    assert by_id["affine_fit"].body == AFFINE_BODY
    assert by_id["affine_fit"].candidate_id == "affine_fit"
    assert [report.passed for report in c.validations] == [False, True, True]
    assert by_id["prefer_first_valid_affine_fit"].target == "propose"
    assert [event.kind for event in c.event_log.events] == [
        "detect", "propose", "validate", "validate", "propose_rule", "validate", "apply"
    ]
    assert sum(event.kind == "apply" for event in c.event_log.events) == 1
    diff = c.final_graph.diff(current)
    assert not diff["added"] and not diff["removed"]
    assert [item["nid"] for item in diff["changed"]] == ["propose"]
    assert c.final_graph.node("propose").body == Lit(NEW)
    assert c.final_graph.node("y").body == INTERCEPT_BODY
    assert current.node("propose").body == Lit(OLD)
    assert current.to_json() == current_json and current.content_hash() == current_hash
    # 二次构造与独立受信 replay 零漂移。
    c_second = run(g4(INTERCEPT_BODY, OLD), h1c1())
    assert c_second.to_json() == c.to_json()
    assert c_second.event_log.head_hash == c.event_log.head_hash
    assert replay(c, g4(INTERCEPT_BODY, OLD), h1c1()).to_json() == c.to_json()

    # 场景 D：v4 C 图上手工 x+3 仍死于 history 关（未被新关遮蔽，0031 §2.5）。
    manual = validate(
        g4(INTERCEPT_BODY, OLD),
        CandidatePatch("history_regress_control", "y", OFFSET_BODY),
        h1c1(),
        probes(),
        ValidationConfig(),
    )
    assert manual.passed is False
    assert manual.gates[1].reason == "history_coverage_regressed"


def test_v3_v4_differential_and_cross_graph_apply_rejected():
    # 0887 P-2 更新（0885 §3.2 #4）：四关收紧后已覆盖反例的精确一致检查不再
    # 依赖 covered_counterexample_monotonic 旗标，v3 与 v4 在 e3 上同拒同因。
    # 原 0030 T2「v3 全过 / v4 拒绝」的差分对照在 e3 上不再可区分，改由
    # h1c1（无已覆盖反例）承担认可路径见证，差分可见性损失已在 0887 登记。
    v3_graph = g3(INTERCEPT_BODY, NEW)
    affine = CandidatePatch("affine_fit", "y", AFFINE_BODY)
    v3_report = validate(v3_graph, affine, e3(), probes(), ValidationConfig())
    assert v3_report.passed is False
    assert v3_report.gates[1].reason == "covered_counterexample_regressed"

    # M4 后半：同一候选在 v4 G2r 上被同一关拒绝（收紧后两版本同因）。
    v4_report = validate(
        g4(INTERCEPT_BODY, NEW), affine, e3(), probes(), ValidationConfig()
    )
    assert v4_report.passed is False
    assert v4_report.gates[1].reason == "covered_counterexample_regressed"
    # 报告并非逐字节相同：一致性关记录的候选哈希含各自 propose meta。
    assert v3_report.to_json() != v4_report.to_json()
    assert v3_report.gates[0].detail["candidate_hash"] != (
        v4_report.gates[0].detail["candidate_hash"]
    )

    # M3：v3 图上的报告跨图 apply 到 v4 图必须被受信重算拒绝。
    # 收紧后该报告本身已不通过，拒绝仍先由「重算不符」触发（哈希不同）。
    with pytest.raises(ValueError, match="重算不符"):
        apply_candidate(
            g4(INTERCEPT_BODY, NEW), v3_report, e3(), probes(), ValidationConfig()
        )

    # M3 强化见证：h1c1 上 v3 报告四关全过，跨图 apply 到 v4 仍被「重算不符」拒绝。
    # 保住原保护意图——通过报告的跨图复用必须被拦，不依赖报告是否通过。
    v3_pass = validate(
        g3(INTERCEPT_BODY, OLD), affine, h1c1(), probes(), ValidationConfig()
    )
    assert v3_pass.passed is True
    assert [gate.reason for gate in v3_pass.gates] == ["ok"] * 4
    with pytest.raises(ValueError, match="重算不符"):
        apply_candidate(
            g4(INTERCEPT_BODY, OLD), v3_pass, h1c1(), probes(), ValidationConfig()
        )

    # 场景 A 的 x+3 在 v3 图 e3 上的死因更新：c5 已覆盖（x+2@4=6/12），
    # x+3@4=7/14 回归，收紧后先死于反例精确一致关（原 history 关被更早的检查遮蔽）。
    v3_offset = validate(
        v3_graph,
        CandidatePatch("history_regress_control", "y", OFFSET_BODY),
        e3(),
        probes(),
        ValidationConfig(),
    )
    assert v3_offset.passed is False
    assert v3_offset.gates[1].reason == "covered_counterexample_regressed"

    # 0030 §4.1 的 history 回归见证意图保留：无已覆盖反例时 x+3 仍死于 history 关。
    v3_offset_h1c1 = validate(
        g3(INTERCEPT_BODY, OLD),
        CandidatePatch("history_regress_control", "y", OFFSET_BODY),
        h1c1(),
        probes(),
        ValidationConfig(),
    )
    assert v3_offset_h1c1.passed is False
    assert v3_offset_h1c1.gates[1].reason == "history_coverage_regressed"
