"""M3-3：概念发明判别装置契约测试（按 docs/0047 冻结）。纲领坐标：Q3+Q7/L3。"""
from __future__ import annotations

import pytest

from causal_rsi.concepts.guard import (
    ConceptCandidate,
    ConceptVerdict,
    classify_concept_candidate,
)
from causal_rsi.ir.expr import Lit, Op, Var
from causal_rsi.ir.graph import CausalIR
from causal_rsi.ir.node import Node
from causal_rsi.modify.evidence import Evidence


def _g0() -> CausalIR:
    """初始错误线性信念 y = x（外部受信构造）。"""
    return CausalIR((
        Node("x", "variable", (), Lit(0)),
        Node("y", "variable", ("x",), Var("x")),
    ))


def _prop() -> tuple[Evidence, ...]:
    """提议侧证据（共用）：恰在 y=x² 上，不足以独立判定。"""
    return (
        Evidence("p1", "counterexample", {"x": 2}, {"y": 4}),
        Evidence("p2", "counterexample", {"x": 3}, {"y": 9}),
    )


def _hold(points: tuple[tuple[int, int], ...]) -> tuple[Evidence, ...]:
    """留出侧证据，eid 升序 h1..hn。"""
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


def test_i1_not_invention_affine_body() -> None:
    """I1：定义体 add(x,3) 仿射 → 非概念发明（类 a1）。"""
    definition = Op("add", (Var("x"), Lit(3)))
    verdict = classify_concept_candidate(
        _g0(),
        _candidate("m1", definition, Var("m1")),
        _mat_direct("m1", definition),
        _prop(),
        _hold(((1, 4), (2, 5), (4, 7))),
    )
    assert verdict.verdict == "not_invention_affine_body"
    assert verdict.checks == {
        "s2_affine_body": True,
        "s3_heldout_supported": None,
        "s4_affine_reachable": None,
    }


def test_i2_not_invention_affine_explanation() -> None:
    """I2：m2=x² 经 div 还原 y=x+1，仿射可达 → 非概念发明（类 a2）。"""
    definition = Op("mul", (Var("x"), Var("x")))
    materialized = CausalIR((
        Node("x", "variable", (), Lit(0)),
        Node("m2", "variable", ("x",), definition),
        Node("y", "variable", ("m2", "x"),
             Op("add", (Op("div", (Var("m2"), Var("x"))), Lit(1)))),
    ))
    verdict = classify_concept_candidate(
        _g0(),
        _candidate("m2", definition,
                   Op("add", (Op("div", (Var("m2"), Var("x"))), Lit(1)))),
        materialized,
        _prop(),
        _hold(((1, 2), (2, 3), (4, 5))),
    )
    assert verdict.verdict == "not_invention_affine_explanation"
    assert verdict.checks == {
        "s2_affine_body": False,
        "s3_heldout_supported": True,
        "s4_affine_reachable": True,
    }
    assert verdict.details["affine_witness"] == {"variable": "x", "a": 1, "b": 1}


def test_i3_concept_candidate_restricted() -> None:
    """I3：y=x² 留出全过且三对仿射拟合全证伪 → 概念发明候选（受限口径）。"""
    definition = Op("mul", (Var("x"), Var("x")))
    verdict = classify_concept_candidate(
        _g0(),
        _candidate("m3", definition, Var("m3")),
        _mat_direct("m3", definition),
        _prop(),
        _hold(((1, 1), (4, 16), (5, 25))),
    )
    assert verdict.verdict == "concept_candidate_restricted"
    assert verdict.checks == {
        "s2_affine_body": False,
        "s3_heldout_supported": True,
        "s4_affine_reachable": False,
    }


def test_i4_rejected_no_support() -> None:
    """I4：真值 y=x²+x，留出首条即失配 → 拒绝（类 c）。"""
    definition = Op("mul", (Var("x"), Var("x")))
    verdict = classify_concept_candidate(
        _g0(),
        _candidate("m4", definition, Var("m4")),
        _mat_direct("m4", definition),
        _prop(),
        _hold(((1, 2), (2, 6), (4, 20))),
    )
    assert verdict.verdict == "rejected_no_support"
    assert verdict.checks == {
        "s2_affine_body": False,
        "s3_heldout_supported": False,
        "s4_affine_reachable": None,
    }
    assert verdict.details["unsupported_eid"] == "h1"
    assert verdict.details["actual"] == 1
    assert verdict.details["expected"] == 2


def test_eid_overlap_rejected() -> None:
    """留出侧与提议侧 eid 相交 → 装置拒绝。"""
    definition = Op("mul", (Var("x"), Var("x")))
    with pytest.raises(ValueError, match="eid 相交"):
        classify_concept_candidate(
            _g0(),
            _candidate("m3", definition, Var("m3")),
            _mat_direct("m3", definition),
            _prop(),
            (Evidence("p1", "counterexample", {"x": 1}, {"y": 1}),
             Evidence("h2", "counterexample", {"x": 4}, {"y": 16}),
             Evidence("h3", "counterexample", {"x": 5}, {"y": 25})),
        )


def test_new_variable_must_be_outside_vocabulary() -> None:
    """new_variable 已在图中 → 装置拒绝。"""
    with pytest.raises(ValueError, match="词汇表外"):
        classify_concept_candidate(
            _g0(),
            _candidate("y", Var("x"), Var("x")),
            _g0(),
            _prop(),
            _hold(((1, 1), (4, 16), (5, 25))),
        )


def test_dangling_definition_reference() -> None:
    """definition 引用未声明变量 → 装置拒绝。"""
    with pytest.raises(ValueError, match="悬空引用"):
        classify_concept_candidate(
            _g0(),
            _candidate("m5", Op("mul", (Var("z"), Var("z"))), Var("m5")),
            _g0(),
            _prop(),
            _hold(((1, 1), (4, 16), (5, 25))),
        )


def test_diff_must_be_single_add_and_single_rewire() -> None:
    """物化图额外改写 x → S1 拒绝（diff 非单点新增+单目标改写）。"""
    definition = Op("mul", (Var("x"), Var("x")))
    bad = CausalIR((
        Node("x", "variable", (), Lit(1)),
        Node("m3", "variable", ("x",), definition),
        Node("y", "variable", ("m3",), Var("m3")),
    ))
    with pytest.raises(ValueError, match="单点新增与单目标改写"):
        classify_concept_candidate(
            _g0(),
            _candidate("m3", definition, Var("m3")),
            bad,
            _prop(),
            _hold(((1, 1), (4, 16), (5, 25))),
        )


def test_heldout_requires_three() -> None:
    """留出侧少于 3 条 → 装置拒绝。"""
    definition = Op("mul", (Var("x"), Var("x")))
    with pytest.raises(ValueError, match="至少 3 条"):
        classify_concept_candidate(
            _g0(),
            _candidate("m3", definition, Var("m3")),
            _mat_direct("m3", definition),
            _prop(),
            _hold(((1, 1), (4, 16))),
        )


def test_json_roundtrip_and_determinism() -> None:
    """候选/判词严格 JSON 往返；同输入二次构造零漂移。"""
    definition = Op("mul", (Var("x"), Var("x")))
    candidate = _candidate("m3", definition, Var("m3"))
    assert ConceptCandidate.from_json(candidate.to_json()) == candidate

    first = classify_concept_candidate(
        _g0(), candidate, _mat_direct("m3", definition), _prop(),
        _hold(((1, 1), (4, 16), (5, 25))),
    )
    second = classify_concept_candidate(
        _g0(), candidate, _mat_direct("m3", definition), _prop(),
        _hold(((1, 1), (4, 16), (5, 25))),
    )
    assert first.to_json() == second.to_json()
    restored = ConceptVerdict.from_json(first.to_json())
    assert restored == first
    assert restored.verdict == "concept_candidate_restricted"
