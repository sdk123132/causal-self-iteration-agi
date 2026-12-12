"""M3-8：D2 第二场景独立复现——立方族 y=x³ 契约测试（按 docs/0052 冻结）。

纲领坐标：Q3/L3（主）；Q7 装置判别力由 0048 PASS 携带；Q2 信任根边界由 0051 D3 PASS 携带。
冻结场景与精确值逐字对照 docs/0052 §1；负对照/见证见 §2。
生产代码零修改零新增（run_concept_loop/classify_concept_candidate 原样复用）；
本单元不重复变异测试（0048/0050 已见证）。
"""
from __future__ import annotations

import pytest

from causal_rsi.concepts.guard import (
    ConceptCandidate,
    ConceptVerdict,
    classify_concept_candidate,
)
from causal_rsi.concepts.loop import (
    LadderPoints,
    replay_concept_loop,
    run_concept_loop,
)
from causal_rsi.ir.expr import Lit, Op, Var
from causal_rsi.ir.graph import CausalIR
from causal_rsi.ir.node import Node
from causal_rsi.modify.evidence import Evidence


def _g0() -> CausalIR:
    """初始错误线性信念 y = x（外部受信构造，docs/0052 §1）。"""
    return CausalIR((
        Node("x", "variable", (), Lit(0)),
        Node("y", "variable", ("x",), Var("x")),
    ))


def _prop(points: tuple[tuple[int, int], ...]) -> tuple[Evidence, ...]:
    return tuple(
        Evidence(f"p{index}", "counterexample", {"x": xv}, {"y": yv})
        for index, (xv, yv) in enumerate(points, start=1)
    )


def _hold(points: tuple[tuple[int, int], ...]) -> tuple[Evidence, ...]:
    return tuple(
        Evidence(f"h{index}", "counterexample", {"x": xv}, {"y": yv})
        for index, (xv, yv) in enumerate(points, start=1)
    )


def _candidate(new_variable: str, definition, rewire_body) -> ConceptCandidate:
    return ConceptCandidate(
        f"c_{new_variable}", new_variable, definition, "y", rewire_body
    )


def _mat_direct(new_variable: str, definition) -> CausalIR:
    """物化：新增 new_variable 节点，y 直接改写为 Var(new_variable)。"""
    return CausalIR((
        Node("x", "variable", (), Lit(0)),
        Node(new_variable, "variable", ("x",), definition),
        Node("y", "variable", (new_variable,), Var(new_variable)),
    ))


# 立方族 LadderPoints（docs/0052 §1 冻结：独立值 216/27/216）。
_LADDER_CUBIC = LadderPoints(
    {"x": 6}, {"x": 3}, {"x": 2}, {"x": 6}, 216, 27, 216,
)

# 立方候选定义：m3 = mul(mul(x,x),x)。
_CUBIC_DEF = Op("mul", (Op("mul", (Var("x"), Var("x"))), Var("x")))


def _cubic_inputs() -> dict:
    """docs/0052 §1 冻结的立方场景全部受信输入。"""
    return {
        "original": _g0(),
        "candidate": _candidate("m3", _CUBIC_DEF, Var("m3")),
        "materialized": _mat_direct("m3", _CUBIC_DEF),
        "proposal_evidence": _prop(((2, 8), (3, 27))),
        "heldout": _hold(((1, 1), (4, 64), (5, 125))),
        "ladder_points": _LADDER_CUBIC,
    }


# ---------------------------------------------------------------- 正向闭环


def test_cubic_positive_seven_events_exact_payloads() -> None:
    """立方正向：终态 installed_verified，7 事件逐 payload 精确对照（0052 §1）。"""
    inputs = _cubic_inputs()
    original = inputs["original"]
    materialized = inputs["materialized"]
    result = run_concept_loop(**inputs)
    assert result.terminal_state == "installed_verified"
    assert result.target == "y"
    assert result.original_hash == original.content_hash()
    assert result.installed_hash == materialized.content_hash()

    events = result.event_log.events
    assert len(events) == 7
    kinds = [event.kind for event in events]
    assert kinds == [
        "gap_detected",
        "candidate_proposed",
        "concept_verdict",
        "concept_installed",
        "ladder1_prediction",
        "ladder2_intervention",
        "ladder3_counterfactual",
    ]
    assert events[0].payload == {
        "target": "y",
        "mismatches": [
            {"eid": "p1", "actual": 2, "expected": 8},
            {"eid": "p2", "actual": 3, "expected": 27},
        ],
    }
    assert events[1].payload == {
        "candidate": inputs["candidate"].to_dict()
    }
    assert events[2].payload == {
        "verdict": ConceptVerdict(
            "concept_candidate_restricted",
            {
                "s2_affine_body": False,
                "s3_heldout_supported": True,
                "s4_affine_reachable": False,
            },
            {},
        ).to_dict()
    }
    assert events[3].payload == {
        "original_hash": original.content_hash(),
        "installed_hash": materialized.content_hash(),
        "new_variable": "m3",
        "rewire_target": "y",
    }
    assert events[4].payload == {
        "observation": {"x": 6},
        "baseline": 6,
        "installed": 216,
        "independent": 216,
    }
    assert events[5].payload == {
        "actions": {"x": 3},
        "baseline": 3,
        "installed": 27,
        "independent": 27,
    }
    assert events[6].payload == {
        "factual": {"x": 2},
        "actions": {"x": 6},
        "factual_y": 8,
        "baseline": 6,
        "installed": 216,
        "independent": 216,
    }
    assert result.ladder == {
        "l1": {"baseline": 6, "installed": 216, "independent": 216},
        "l2": {"baseline": 3, "installed": 27, "independent": 27},
        "l3": {
            "factual_y": 8,
            "baseline": 6,
            "installed": 216,
            "independent": 216,
        },
    }


def test_cubic_guard_verdict_restricted() -> None:
    """classify 直接判词：concept_candidate_restricted {s2:F, s3:T, s4:F}（0052 §1 S5）。"""
    verdict = classify_concept_candidate(
        _g0(),
        _candidate("m3", _CUBIC_DEF, Var("m3")),
        _mat_direct("m3", _CUBIC_DEF),
        _prop(((2, 8), (3, 27))),
        _hold(((1, 1), (4, 64), (5, 125))),
    )
    assert verdict.verdict == "concept_candidate_restricted"
    assert verdict.checks == {
        "s2_affine_body": False,
        "s3_heldout_supported": True,
        "s4_affine_reachable": False,
    }
    assert verdict.details == {}


def test_cubic_run_must_not_mutate_inputs() -> None:
    """闭环不得改动受信输入图（G0/G1 不变）。"""
    inputs = _cubic_inputs()
    before_original = inputs["original"].to_json()
    before_materialized = inputs["materialized"].to_json()
    run_concept_loop(**inputs)
    assert inputs["original"].to_json() == before_original
    assert inputs["materialized"].to_json() == before_materialized


def test_cubic_determinism_zero_drift() -> None:
    """同输入二次构造零漂移：head_hash 与 to_json 精确相等。"""
    first = run_concept_loop(**_cubic_inputs())
    second = run_concept_loop(**_cubic_inputs())
    assert first.event_log.head_hash == second.event_log.head_hash
    assert first.to_json() == second.to_json()


def test_cubic_replay_semantic_equality() -> None:
    """replay_concept_loop：受信重放与原链 to_json 精确相等。"""
    inputs = _cubic_inputs()
    recorded = run_concept_loop(**inputs)
    replayed = replay_concept_loop(
        **inputs,
        recorded=recorded.event_log,
        expected_head_hash=recorded.event_log.head_hash,
    )
    assert replayed.to_json() == recorded.to_json()
    assert replayed.event_log.to_json() == recorded.event_log.to_json()


# ------------------------------------------------------------------- 负对照


def test_nc1c_affine_candidate_rejected() -> None:
    """NC1''：仿射体候选 add(x,3) → rejected_by_guard，恰 3 事件（0052 §2）。"""
    definition = Op("add", (Var("x"), Lit(3)))
    result = run_concept_loop(
        _g0(),
        _candidate("m1", definition, Var("m1")),
        _mat_direct("m1", definition),
        _prop(((2, 8), (3, 27))),
        _hold(((1, 1), (4, 64), (5, 125))),
        _LADDER_CUBIC,
    )
    assert result.terminal_state == "rejected_by_guard"
    assert len(result.event_log.events) == 3
    assert result.installed_hash is None
    assert result.event_log.events[2].payload["verdict"]["verdict"] == (
        "not_invention_affine_body"
    )
    # G0 不变：无安装哈希且终态早于安装。
    assert result.ladder is None


def test_nc2c_heldout_mismatch_rejected() -> None:
    """NC2''：留出失配 (1,2),(2,6),(4,20) → rejected_no_support details h1/1/2（0052 §2）。"""
    result = run_concept_loop(
        _g0(),
        _candidate("m3", _CUBIC_DEF, Var("m3")),
        _mat_direct("m3", _CUBIC_DEF),
        _prop(((2, 8), (3, 27))),
        _hold(((1, 2), (2, 6), (4, 20))),
        _LADDER_CUBIC,
    )
    assert result.terminal_state == "rejected_by_guard"
    assert len(result.event_log.events) == 3
    assert result.event_log.events[2].payload["verdict"]["verdict"] == (
        "rejected_no_support"
    )
    assert result.event_log.events[2].payload["verdict"]["details"] == {
        "unsupported_eid": "h1",
        "actual": 1,
        "expected": 2,
    }


def test_nc3c_no_gap_zero_events() -> None:
    """NC3''：E_prop 与 G0 一致 (2,2),(3,3) → no_gap，0 事件（0052 §2）。"""
    inputs = _cubic_inputs()
    inputs["proposal_evidence"] = _prop(((2, 2), (3, 3)))
    result = run_concept_loop(**inputs)
    assert result.terminal_state == "no_gap"
    assert len(result.event_log.events) == 0
    assert result.installed_hash is None
    assert result.verdict_json is None
    assert result.ladder is None


def test_w1c_ladder_verification_failed() -> None:
    """W1''：independent_l1=215（错误）→ ladder_verification_failed，链止于 4 事件（0052 §2）。"""
    inputs = _cubic_inputs()
    inputs["ladder_points"] = LadderPoints(
        {"x": 6}, {"x": 3}, {"x": 2}, {"x": 6}, 215, 27, 216,
    )
    result = run_concept_loop(**inputs)
    assert result.terminal_state == "ladder_verification_failed"
    events = result.event_log.events
    assert len(events) == 4
    assert events[-1].kind == "concept_installed"
    assert result.ladder is None


# ------------------------------------------------------- 语义重放与防篡改 NC4''


def test_nc4c_tampered_payload_replay_rejected() -> None:
    """NC4''：合法重哈希篡改（installed 216→215）→ verify 通过但 replay ValueError 拒绝。"""
    from causal_rsi.audit.eventlog import EventLog

    recorded = run_concept_loop(**_cubic_inputs())
    entries = [(event.kind, event.payload) for event in recorded.event_log.events]
    # 篡改 ladder1_prediction 的 installed 读数 216 -> 215。
    kind, payload = entries[4]
    assert kind == "ladder1_prediction" and payload["installed"] == 216
    entries[4] = (kind, {**payload, "installed": 215})

    # 逐事件 append 重建整链：每步重算哈希，链自洽（合法重哈希篡改）。
    tampered = EventLog()
    for entry_kind, entry_payload in entries:
        tampered.append(entry_kind, entry_payload)
    assert tampered.verify()

    inputs = _cubic_inputs()
    with pytest.raises(ValueError, match="重放链不匹配"):
        replay_concept_loop(
            **inputs,
            recorded=tampered,
            expected_head_hash=tampered.head_hash,
        )
