"""M5-65：多项式可达排除关门契约测试（按 docs/0133 冻结）。纲领坐标：Q3/Q7。"""
from __future__ import annotations

import pytest

from causal_rsi.concepts.guard import (
    ConceptCandidate,
    ConceptVerdict,
    classify_concept_candidate,
)
from causal_rsi.concepts.polyreach import classify_with_polynomial_gate
from causal_rsi.ir.expr import Lit, Op, Var
from causal_rsi.ir.graph import CausalIR
from causal_rsi.ir.node import Node
from causal_rsi.modify.evidence import Evidence

_DEGREE = 2


def _g0() -> CausalIR:
    return CausalIR((
        Node("x", "variable", (), Lit(0)),
        Node("y", "variable", ("x",), Var("x")),
    ))


def _prop(points: tuple[tuple[int, object], ...]) -> tuple[Evidence, ...]:
    return tuple(
        Evidence(f"p{index}", "counterexample", {"x": xv}, {"y": yv})
        for index, (xv, yv) in enumerate(points, start=1)
    )


def _hold(points: tuple[tuple[int, object], ...]) -> tuple[Evidence, ...]:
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


def _run(candidate, materialized, prop, hold, degree=_DEGREE) -> ConceptVerdict:
    return classify_with_polynomial_gate(
        _g0(), candidate, materialized, prop, hold, degree
    )


def test_f1_polynomial_exclusion_exact_witness() -> None:
    """F1：x² 在 d=2 下被多项式可达排除，witness 系数精确 [0,0,1]。"""
    definition = Op("mul", (Var("x"), Var("x")))
    verdict = _run(
        _candidate("m2", definition, Var("m2")),
        _mat_direct("m2", definition),
        _prop(((2, 4), (3, 9))),
        _hold(((1, 1), (2, 4), (3, 9), (4, 16))),
    )
    assert verdict.verdict == "not_invention_polynomial_explanation"
    assert verdict.checks == {
        "s2_affine_body": False,
        "s3_heldout_supported": True,
        "s4_affine_reachable": False,
    }
    assert verdict.details["polynomial_witness"] == {
        "variable": "x",
        "coefficients": [0, 0, 1],
        "max_degree": 2,
    }
    assert "s4b_polynomial_reachable" not in verdict.details


def test_f2_cubic_not_excluded_at_degree2() -> None:
    """F2：x³ 在 d=2 下不得排除（次数诚实）；拟合 6x²−11x+6 验 x=4 得 58≠64。"""
    definition = Op("mul", (Op("mul", (Var("x"), Var("x"))), Var("x")))
    verdict = _run(
        _candidate("m3", definition, Var("m3")),
        _mat_direct("m3", definition),
        _prop(((2, 8), (3, 27))),
        _hold(((1, 1), (2, 8), (3, 27), (4, 64))),
    )
    assert verdict.verdict == "concept_candidate_restricted"
    assert verdict.details["s4b_polynomial_reachable"] is False
    assert verdict.details["max_degree"] == 2


def test_f3_reciprocal_family_restricted() -> None:
    """F3：全新留出族 1/(x+1)（二进制精确有理点）通过 S3 且不被 S4b 错杀。"""
    definition = Op("div", (Lit(1), Op("add", (Var("x"), Lit(1)))))
    verdict = _run(
        _candidate("m", definition, Var("m")),
        _mat_direct("m", definition),
        _prop(((0, 1), (1, 0.5))),
        _hold(((1, 0.5), (3, 0.25), (7, 0.125), (15, 0.0625))),
    )
    assert verdict.verdict == "concept_candidate_restricted"
    assert verdict.checks == {
        "s2_affine_body": False,
        "s3_heldout_supported": True,
        "s4_affine_reachable": False,
    }
    assert verdict.details["s4b_polynomial_reachable"] is False


def test_f4_antivacuity_three_points_refuses() -> None:
    """F4：n=3 < d+2=4 时拒绝排除（反恒真门槛）；三点永远可插值不构成证伪。"""
    definition = Op("mul", (Var("x"), Var("x")))
    verdict = _run(
        _candidate("m2", definition, Var("m2")),
        _mat_direct("m2", definition),
        _prop(((2, 4), (3, 9))),
        _hold(((1, 1), (2, 4), (3, 9))),
    )
    assert verdict.verdict == "concept_candidate_restricted"
    assert verdict.details["s4b_polynomial_reachable"] is False


def test_nc_affine_body_precedence_unchanged() -> None:
    """NC-A：仿射体仍由 S2 优先拒绝，details 不含任何 s4b 键。"""
    definition = Op("add", (Var("x"), Lit(3)))
    verdict = _run(
        _candidate("m1", definition, Var("m1")),
        _mat_direct("m1", definition),
        _prop(((2, 5), (3, 6))),
        _hold(((1, 4), (2, 5), (4, 7), (5, 8))),
    )
    assert verdict.verdict == "not_invention_affine_body"
    assert "s4b_polynomial_reachable" not in verdict.details
    assert "polynomial_witness" not in verdict.details


def test_nc_no_support_details_exact() -> None:
    """NC-B：F3 之 h2 期望改为 1/8（实际 1/4）→ rejected_no_support 精确 details。"""
    definition = Op("div", (Lit(1), Op("add", (Var("x"), Lit(1)))))
    verdict = _run(
        _candidate("m", definition, Var("m")),
        _mat_direct("m", definition),
        _prop(((0, 1), (1, 0.5))),
        _hold(((1, 0.5), (3, 0.125), (7, 0.125), (15, 0.0625))),
    )
    assert verdict.verdict == "rejected_no_support"
    assert verdict.details["unsupported_eid"] == "h2"
    assert verdict.details["actual"] == 0.25
    assert verdict.details["expected"] == 0.125


def test_nc_zero_drift_legacy_entry() -> None:
    """NC-C：旧入口对 0047 I1–I4 判词与 checks 冻结不变（默认关闭零漂移）。"""
    sq = Op("mul", (Var("x"), Var("x")))
    legacy = classify_concept_candidate(
        _g0(),
        _candidate("m3", sq, Var("m3")),
        _mat_direct("m3", sq),
        _prop(((2, 4), (3, 9))),
        _hold(((1, 1), (4, 16), (5, 25))),
    )
    assert legacy.verdict == "concept_candidate_restricted"
    assert legacy.checks == {
        "s2_affine_body": False,
        "s3_heldout_supported": True,
        "s4_affine_reachable": False,
    }
    assert legacy.details == {}
    affine = classify_concept_candidate(
        _g0(),
        _candidate("m1", Op("add", (Var("x"), Lit(3))), Var("m1")),
        _mat_direct("m1", Op("add", (Var("x"), Lit(3)))),
        _prop(((2, 4), (3, 9))),
        _hold(((1, 4), (2, 5), (4, 7))),
    )
    assert affine.verdict == "not_invention_affine_body"


def test_max_degree_validation() -> None:
    """参数契约（docs/0133 §1.3）：仅接受 int >= 2。"""
    definition = Op("mul", (Var("x"), Var("x")))
    candidate = _candidate("m2", definition, Var("m2"))
    materialized = _mat_direct("m2", definition)
    prop = _prop(((2, 4), (3, 9)))
    hold = _hold(((1, 1), (2, 4), (3, 9), (4, 16)))
    for bad in (0, 1, -1, True, 1.5, "2", None):
        with pytest.raises(ValueError, match="max_degree"):
            classify_with_polynomial_gate(
                _g0(), candidate, materialized, prop, hold, bad
            )


def test_determinism_and_json_roundtrip() -> None:
    """同输入二次构造零漂移；判词 JSON 严格往返。"""
    definition = Op("mul", (Var("x"), Var("x")))
    candidate = _candidate("m2", definition, Var("m2"))
    materialized = _mat_direct("m2", definition)
    prop = _prop(((2, 4), (3, 9)))
    hold = _hold(((1, 1), (2, 4), (3, 9), (4, 16)))
    first = _run(candidate, materialized, prop, hold)
    second = _run(candidate, materialized, prop, hold)
    assert first.to_json() == second.to_json()
    restored = ConceptVerdict.from_json(first.to_json())
    assert restored == first
    assert restored.verdict == "not_invention_polynomial_explanation"


def test_old_entry_still_calls_x2_invention() -> None:
    """对照存证：旧入口对 F1 同款输入仍判 restricted——关门修复的正是此过判。"""
    definition = Op("mul", (Var("x"), Var("x")))
    legacy = classify_concept_candidate(
        _g0(),
        _candidate("m2", definition, Var("m2")),
        _mat_direct("m2", definition),
        _prop(((2, 4), (3, 9))),
        _hold(((1, 1), (2, 4), (3, 9), (4, 16))),
    )
    assert legacy.verdict == "concept_candidate_restricted"
