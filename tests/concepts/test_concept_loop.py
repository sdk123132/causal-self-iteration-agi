"""M3-5：概念发明最小闭环 D2 契约测试（按 docs/0049 冻结）。

纲领坐标：Q3/L3（主）；Q2/Q7 由 0048 PASS 读数携带。
冻结场景与精确值逐字对照 docs/0049 §2；负对照/见证/变异见 §3。
"""
from __future__ import annotations

import pytest

from causal_rsi.concepts.guard import (
    ConceptCandidate,
    ConceptVerdict,
    classify_concept_candidate,
)
from causal_rsi.concepts.loop import (
    ConceptLoopResult,
    LadderPoints,
    replay_concept_loop,
    run_concept_loop,
)
from causal_rsi.ir.expr import Lit, Op, Var
from causal_rsi.ir.graph import CausalIR
from causal_rsi.ir.node import Node
from causal_rsi.modify.evidence import Evidence


def _g0() -> CausalIR:
    """初始错误线性信念 y = x（外部受信构造，docs/0049 §2）。"""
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


_LADDER = LadderPoints(
    {"x": 6}, {"x": 3}, {"x": 2}, {"x": 6}, 36, 9, 36,
)


def _i3_inputs() -> dict:
    """docs/0049 §2 冻结 I3 正向场景的全部受信输入。"""
    definition = Op("mul", (Var("x"), Var("x")))
    return {
        "original": _g0(),
        "candidate": _candidate("m3", definition, Var("m3")),
        "materialized": _mat_direct("m3", definition),
        "proposal_evidence": _prop(((2, 4), (3, 9))),
        "heldout": _hold(((1, 1), (4, 16), (5, 25))),
        "ladder_points": _LADDER,
    }


# ---------------------------------------------------------------- P1 缺口检测


def test_p1_gap_detection_payload() -> None:
    """P1：E_prop 在 G0 上逐条 predict，失配项按 eid 升序入 mismatches。"""
    result = run_concept_loop(**_i3_inputs())
    assert result.terminal_state == "installed_verified"
    kinds = [event.kind for event in result.event_log.events]
    assert kinds[0] == "gap_detected"
    assert result.event_log.events[0].payload == {
        "target": "y",
        "mismatches": [
            {"eid": "p1", "actual": 2, "expected": 4},
            {"eid": "p2", "actual": 3, "expected": 9},
        ],
    }


def test_p1_evidence_missing_target_raises() -> None:
    """证据缺目标期望值属协议违规， ValueError。"""
    bad = (Evidence("p1", "counterexample", {"x": 2}, {"z": 4}),)
    with pytest.raises(ValueError):
        run_concept_loop(
            _g0(),
            _candidate("m3", Op("mul", (Var("x"), Var("x"))), Var("m3")),
            _mat_direct("m3", Op("mul", (Var("x"), Var("x")))),
            bad,
            _hold(((1, 1), (4, 16), (5, 25))),
            _LADDER,
        )


# ------------------------------------------------------------------ 正向闭环


def test_i3_positive_seven_events_exact_payloads() -> None:
    """I3 正向：终态 installed_verified，7 事件逐 payload 精确对照。"""
    inputs = _i3_inputs()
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
            {"eid": "p1", "actual": 2, "expected": 4},
            {"eid": "p2", "actual": 3, "expected": 9},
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
        "installed": 36,
        "independent": 36,
    }
    assert events[5].payload == {
        "actions": {"x": 3},
        "baseline": 3,
        "installed": 9,
        "independent": 9,
    }
    assert events[6].payload == {
        "factual": {"x": 2},
        "actions": {"x": 6},
        "factual_y": 4,
        "baseline": 6,
        "installed": 36,
        "independent": 36,
    }
    assert result.ladder == {
        "l1": {"baseline": 6, "installed": 36, "independent": 36},
        "l2": {"baseline": 3, "installed": 9, "independent": 9},
        "l3": {
            "factual_y": 4,
            "baseline": 6,
            "installed": 36,
            "independent": 36,
        },
    }


def test_run_must_not_mutate_inputs() -> None:
    """闭环不得改动受信输入图（G0/G1 不变）。"""
    inputs = _i3_inputs()
    before_original = inputs["original"].to_json()
    before_materialized = inputs["materialized"].to_json()
    run_concept_loop(**inputs)
    assert inputs["original"].to_json() == before_original
    assert inputs["materialized"].to_json() == before_materialized


def test_determinism_zero_drift() -> None:
    """同输入二次构造零漂移：head_hash 与 to_json 精确相等。"""
    first = run_concept_loop(**_i3_inputs())
    second = run_concept_loop(**_i3_inputs())
    assert first.event_log.head_hash == second.event_log.head_hash
    assert first.to_json() == second.to_json()


def test_replay_semantic_equality() -> None:
    """replay_concept_loop：受信重跑与原链 to_json 精确相等。"""
    inputs = _i3_inputs()
    recorded = run_concept_loop(**inputs)
    replayed = replay_concept_loop(
        **inputs,
        recorded=recorded.event_log,
        expected_head_hash=recorded.event_log.head_hash,
    )
    assert replayed.to_json() == recorded.to_json()
    assert replayed.event_log.to_json() == recorded.event_log.to_json()


def test_replay_rejects_wrong_head_hash() -> None:
    """expected_head_hash 不符 → verify 拒绝。"""
    inputs = _i3_inputs()
    recorded = run_concept_loop(**inputs)
    with pytest.raises(ValueError, match="日志头哈希不符"):
        replay_concept_loop(
            **inputs,
            recorded=recorded.event_log,
            expected_head_hash="0" * 64,
        )


# ------------------------------------------------------------------- 负对照


def test_nc1_rejected_by_guard() -> None:
    """NC1：I1 候选（仿射体）→ rejected_by_guard，恰 3 事件。"""
    definition = Op("add", (Var("x"), Lit(3)))
    result = run_concept_loop(
        _g0(),
        _candidate("m1", definition, Var("m1")),
        _mat_direct("m1", definition),
        _prop(((2, 4), (3, 9))),
        _hold(((1, 4), (2, 5), (4, 7))),
        _LADDER,
    )
    assert result.terminal_state == "rejected_by_guard"
    assert len(result.event_log.events) == 3
    assert result.installed_hash is None
    assert result.event_log.events[2].payload["verdict"]["verdict"] == (
        "not_invention_affine_body"
    )


def test_nc2_rejected_by_guard() -> None:
    """NC2：I4 候选（留出失配）→ rejected_by_guard，恰 3 事件。"""
    definition = Op("mul", (Var("x"), Var("x")))
    result = run_concept_loop(
        _g0(),
        _candidate("m4", definition, Var("m4")),
        _mat_direct("m4", definition),
        _prop(((2, 4), (3, 9))),
        _hold(((1, 2), (2, 6), (4, 20))),
        _LADDER,
    )
    assert result.terminal_state == "rejected_by_guard"
    assert len(result.event_log.events) == 3
    assert result.event_log.events[2].payload["verdict"]["verdict"] == (
        "rejected_no_support"
    )


def test_nc3_no_gap_zero_events() -> None:
    """NC3：E_prop 与 G0 一致 → no_gap，0 事件。"""
    inputs = _i3_inputs()
    inputs["proposal_evidence"] = _prop(((2, 2), (3, 3)))
    result = run_concept_loop(**inputs)
    assert result.terminal_state == "no_gap"
    assert len(result.event_log.events) == 0
    assert result.installed_hash is None
    assert result.verdict_json is None
    assert result.ladder is None


def test_w1_ladder_verification_failed() -> None:
    """W1：独立值 35（错误）→ ladder_verification_failed，链止于 4 事件。"""
    inputs = _i3_inputs()
    inputs["ladder_points"] = LadderPoints(
        {"x": 6}, {"x": 3}, {"x": 2}, {"x": 6}, 35, 9, 36,
    )
    result = run_concept_loop(**inputs)
    assert result.terminal_state == "ladder_verification_failed"
    events = result.event_log.events
    assert len(events) == 4
    assert events[-1].kind == "concept_installed"
    assert result.ladder is None


# ------------------------------------------------------- 语义重放与防篡改 NC4


def test_nc4_tampered_payload_replay_rejected() -> None:
    """NC4：合法重哈希篡改链（自洽）→ verify 通过但 replay 拒绝。"""
    from causal_rsi.audit.eventlog import EventLog

    recorded = run_concept_loop(**_i3_inputs())
    entries = [(event.kind, event.payload) for event in recorded.event_log.events]
    # 篡改 ladder1_prediction 的 installed 读数 36 -> 35。
    kind, payload = entries[4]
    assert kind == "ladder1_prediction" and payload["installed"] == 36
    entries[4] = (kind, {**payload, "installed": 35})

    # 逐事件 append 重建整链：每步重算哈希，链自洽（合法重哈希篡改）。
    tampered = EventLog()
    for entry_kind, entry_payload in entries:
        tampered.append(entry_kind, entry_payload)
    assert tampered.verify()

    inputs = _i3_inputs()
    with pytest.raises(ValueError, match="重放链不匹配"):
        replay_concept_loop(
            **inputs,
            recorded=tampered,
            expected_head_hash=tampered.head_hash,
        )


# ------------------------------------------------------------- 数据契约往返


def test_concept_loop_result_json_roundtrip() -> None:
    """ConceptLoopResult 严格 JSON 往返（含事件链与阶梯读数）。"""
    result = run_concept_loop(**_i3_inputs())
    restored = ConceptLoopResult.from_json(result.to_json())
    assert restored == result
    assert restored.terminal_state == "installed_verified"
    assert restored.event_log.to_json() == result.event_log.to_json()
    assert restored.ladder == result.ladder


def test_ladder_points_immutable_and_roundtrip() -> None:
    """LadderPoints 不可变且严格 JSON 往返。"""
    ladder = _LADDER
    with pytest.raises(Exception):
        ladder.ladder1_observation = {"x": 1}  # type: ignore[misc]
    with pytest.raises(Exception):
        ladder.independent_l1 = 1  # type: ignore[misc]
    restored = LadderPoints.from_json(ladder.to_json())
    assert restored == ladder
    assert restored.to_dict() == ladder.to_dict()
    assert restored.ladder1_observation == {"x": 6}
    assert restored.ladder2_actions == {"x": 3}
    assert restored.ladder3_factual == {"x": 2}
    assert restored.ladder3_actions == {"x": 6}
    assert restored.independent_l1 == 36
    assert restored.independent_l2 == 9
    assert restored.independent_l3 == 36


def test_negative_result_json_roundtrip() -> None:
    """负终态结果同样严格 JSON 往返（rejected_by_guard 3 事件链）。"""
    definition = Op("add", (Var("x"), Lit(3)))
    result = run_concept_loop(
        _g0(),
        _candidate("m1", definition, Var("m1")),
        _mat_direct("m1", definition),
        _prop(((2, 4), (3, 9))),
        _hold(((1, 4), (2, 5), (4, 7))),
        _LADDER,
    )
    restored = ConceptLoopResult.from_json(result.to_json())
    assert restored == result
    assert restored.installed_hash is None
    assert restored.ladder is None
    assert ConceptVerdict.from_json(restored.verdict_json).verdict == (
        "not_invention_affine_body"
    )


def test_guard_module_unchanged() -> None:
    """classify 原样调用语义未漂移（0048 PASS 口径自检）。"""
    definition = Op("mul", (Var("x"), Var("x")))
    verdict = classify_concept_candidate(
        _g0(),
        _candidate("m3", definition, Var("m3")),
        _mat_direct("m3", definition),
        _prop(((2, 4), (3, 9))),
        _hold(((1, 1), (4, 16), (5, 25))),
    )
    assert verdict.verdict == "concept_candidate_restricted"
