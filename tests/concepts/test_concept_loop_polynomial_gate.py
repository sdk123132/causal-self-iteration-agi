"""M5-66：多项式可达排除关门闭环集成契约测试（按 docs/0135 冻结）。

纲领坐标：Q3/Q7。冻结场景与精确值逐字对照 docs/0135 §2/§3。
默认路径（不传 kwarg）零行为变化由 G3 与既有 0049/0052 套件共同见证。
"""
from __future__ import annotations

import pytest

from causal_rsi.concepts.guard import ConceptCandidate, ConceptVerdict
from causal_rsi.concepts.loop import (
    LadderPoints,
    replay_concept_loop,
    run_concept_loop,
)
from causal_rsi.ir.expr import Lit, Op, Var
from causal_rsi.ir.graph import CausalIR
from causal_rsi.ir.node import Node
from causal_rsi.modify.evidence import Evidence

_DEGREE = 2


def _g0() -> CausalIR:
    """初始错误线性信念 y = x（0049/0052 同款，docs/0135 §2）。"""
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
    return CausalIR((
        Node("x", "variable", (), Lit(0)),
        Node(new_variable, "variable", ("x",), definition),
        Node("y", "variable", (new_variable,), Var(new_variable)),
    ))


_SQ_DEF = Op("mul", (Var("x"), Var("x")))
_CUBIC_DEF = Op("mul", (Op("mul", (Var("x"), Var("x"))), Var("x")))

_LADDER = LadderPoints(
    {"x": 6}, {"x": 3}, {"x": 2}, {"x": 6}, 36, 9, 36,
)
_LADDER_CUBIC = LadderPoints(
    {"x": 6}, {"x": 3}, {"x": 2}, {"x": 6}, 216, 27, 216,
)


def _g1_inputs() -> dict:
    """docs/0135 §2 G1 冻结：x² 候选 + 4 条留出 + 关门 d=2。"""
    return {
        "original": _g0(),
        "candidate": _candidate("m2", _SQ_DEF, Var("m2")),
        "materialized": _mat_direct("m2", _SQ_DEF),
        "proposal_evidence": _prop(((2, 4), (3, 9))),
        "heldout": _hold(((1, 1), (2, 4), (3, 9), (4, 16))),
        "ladder_points": _LADDER,
        "polynomial_gate_max_degree": _DEGREE,
    }


def _g2_inputs() -> dict:
    """docs/0135 §2 G2 冻结：x³ 候选 + 4 条留出 + 关门 d=2。"""
    return {
        "original": _g0(),
        "candidate": _candidate("m3", _CUBIC_DEF, Var("m3")),
        "materialized": _mat_direct("m3", _CUBIC_DEF),
        "proposal_evidence": _prop(((2, 8), (3, 27))),
        "heldout": _hold(((1, 1), (2, 8), (3, 27), (4, 64))),
        "ladder_points": _LADDER_CUBIC,
        "polynomial_gate_max_degree": _DEGREE,
    }


def _i3_inputs() -> dict:
    """docs/0135 §2 G3 冻结：0049 I3 全部受信输入（默认路径）。"""
    return {
        "original": _g0(),
        "candidate": _candidate("m3", _SQ_DEF, Var("m3")),
        "materialized": _mat_direct("m3", _SQ_DEF),
        "proposal_evidence": _prop(((2, 4), (3, 9))),
        "heldout": _hold(((1, 1), (4, 16), (5, 25))),
        "ladder_points": _LADDER,
    }


# ------------------------------------------------------- G1 关门开启排除 x²


def test_g1_polynomial_exclusion_rejected_exact_payloads() -> None:
    """G1：x² 在关门 d=2 下 P4 被 rejected_by_guard，恰 3 事件逐 payload 精确。"""
    inputs = _g1_inputs()
    result = run_concept_loop(**inputs)
    assert result.terminal_state == "rejected_by_guard"
    assert result.target == "y"
    assert result.installed_hash is None
    assert result.ladder is None
    assert result.original_hash == inputs["original"].content_hash()

    events = result.event_log.events
    assert len(events) == 3
    kinds = [event.kind for event in events]
    assert kinds == ["gap_detected", "candidate_proposed", "concept_verdict"]
    assert events[0].payload == {
        "target": "y",
        "mismatches": [
            {"eid": "p1", "actual": 2, "expected": 4},
            {"eid": "p2", "actual": 3, "expected": 9},
        ],
    }
    assert events[1].payload == {"candidate": inputs["candidate"].to_dict()}
    assert events[2].payload == {
        "verdict": ConceptVerdict(
            "not_invention_polynomial_explanation",
            {
                "s2_affine_body": False,
                "s3_heldout_supported": True,
                "s4_affine_reachable": False,
            },
            {
                "polynomial_witness": {
                    "variable": "x",
                    "coefficients": [0, 0, 1],
                    "max_degree": 2,
                }
            },
        ).to_dict()
    }
    restored = ConceptVerdict.from_json(result.verdict_json)
    assert restored.verdict == "not_invention_polynomial_explanation"


# ------------------------------------------- G2 关门开启受限 x³ 全环 P1–P7


def test_g2_cubic_gate_restricted_seven_events_exact_payloads() -> None:
    """G2：x³ 在关门 d=2 下 restricted 并走满 7 事件达 installed_verified。"""
    inputs = _g2_inputs()
    original = inputs["original"]
    materialized = inputs["materialized"]
    result = run_concept_loop(**inputs)
    assert result.terminal_state == "installed_verified"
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
    assert events[1].payload == {"candidate": inputs["candidate"].to_dict()}
    assert events[2].payload == {
        "verdict": ConceptVerdict(
            "concept_candidate_restricted",
            {
                "s2_affine_body": False,
                "s3_heldout_supported": True,
                "s4_affine_reachable": False,
            },
            {"max_degree": 2, "s4b_polynomial_reachable": False},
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


def test_g2_determinism_zero_drift() -> None:
    """G2 同款输入二次构造零漂移：head_hash 与 to_json 精确相等。"""
    first = run_concept_loop(**_g2_inputs())
    second = run_concept_loop(**_g2_inputs())
    assert first.event_log.head_hash == second.event_log.head_hash
    assert first.to_json() == second.to_json()


# ------------------------------------------------------- G3 默认路径零漂移


def test_g3_default_path_zero_drift_explicit_none() -> None:
    """G3：不传 kwarg 与显式 None 逐字节一致；verdict details 仍为空 dict。"""
    inputs = _i3_inputs()
    default_run = run_concept_loop(**inputs)
    explicit_none = run_concept_loop(**inputs, polynomial_gate_max_degree=None)
    assert default_run.to_json() == explicit_none.to_json()
    assert default_run.terminal_state == "installed_verified"
    assert len(default_run.event_log.events) == 7
    verdict_payload = default_run.event_log.events[2].payload["verdict"]
    assert verdict_payload == ConceptVerdict(
        "concept_candidate_restricted",
        {
            "s2_affine_body": False,
            "s3_heldout_supported": True,
            "s4_affine_reachable": False,
        },
        {},
    ).to_dict()


# ------------------------------------------------- G4/G5 重放透传与错配拒绝


def test_g4_replay_with_gate_semantic_equality() -> None:
    """G4：G2 录制链 + replay 带 d=2 透传 → 重放与录制逐字节相等。"""
    inputs = _g2_inputs()
    recorded = run_concept_loop(**inputs)
    replayed = replay_concept_loop(
        **inputs,
        recorded=recorded.event_log,
        expected_head_hash=recorded.event_log.head_hash,
    )
    assert replayed.to_json() == recorded.to_json()
    assert replayed.event_log.to_json() == recorded.event_log.to_json()


def test_g5_replay_gate_mismatch_rejected() -> None:
    """G5：G1 录制链（d=2）+ replay 不带 kwarg → 重跑分叉，ValueError 拒绝。"""
    recorded = run_concept_loop(**_g1_inputs())
    replay_inputs = _g1_inputs()
    replay_inputs.pop("polynomial_gate_max_degree")
    with pytest.raises(ValueError, match="重放链不匹配"):
        replay_concept_loop(
            **replay_inputs,
            recorded=recorded.event_log,
            expected_head_hash=recorded.event_log.head_hash,
        )


# ------------------------------------------------------------- G6 参数契约


def test_g6_gate_param_contract() -> None:
    """G6：polynomial_gate_max_degree 仅接受 None 或 int>=2，逐值拒绝。"""
    inputs = _g1_inputs()
    inputs.pop("polynomial_gate_max_degree")
    for bad in (0, 1, -1, True, 1.5, "2"):
        with pytest.raises(ValueError, match="max_degree"):
            run_concept_loop(**inputs, polynomial_gate_max_degree=bad)


# ------------------------------------------- G7/G8/G9 关门路径下的既有语义


def test_g7_no_gap_under_gate() -> None:
    """G7：E_prop 与 G0 一致时关门开启仍 no_gap，0 事件。"""
    inputs = _g2_inputs()
    inputs["proposal_evidence"] = _prop(((2, 2), (3, 3)))
    result = run_concept_loop(**inputs)
    assert result.terminal_state == "no_gap"
    assert len(result.event_log.events) == 0
    assert result.installed_hash is None
    assert result.verdict_json is None
    assert result.ladder is None


def test_g8_ladder_failure_under_gate() -> None:
    """G8：independent_l1=215（错误）→ ladder_verification_failed，链止 4 事件。"""
    inputs = _g2_inputs()
    inputs["ladder_points"] = LadderPoints(
        {"x": 6}, {"x": 3}, {"x": 2}, {"x": 6}, 215, 27, 216,
    )
    result = run_concept_loop(**inputs)
    assert result.terminal_state == "ladder_verification_failed"
    events = result.event_log.events
    assert len(events) == 4
    assert events[-1].kind == "concept_installed"
    assert result.ladder is None


def test_g9_run_must_not_mutate_inputs() -> None:
    """G9：关门路径下闭环不得改动受信输入图（G0/G1 不变）。"""
    inputs = _g2_inputs()
    before_original = inputs["original"].to_json()
    before_materialized = inputs["materialized"].to_json()
    run_concept_loop(**inputs)
    assert inputs["original"].to_json() == before_original
    assert inputs["materialized"].to_json() == before_materialized
