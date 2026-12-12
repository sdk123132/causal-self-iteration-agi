"""M5-65：多项式可达排除关门（按 docs/0133 冻结实现）。纲领坐标：Q3/Q7。

结构性默认关闭：本模块不在任何旧调用路径上；旧入口
classify_concept_candidate 零改动。包装语义——仅当旧装置判
concept_candidate_restricted 时运行 S4b；其余判词原样返回。
"""
from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction

from ..ir.graph import CausalIR
from ..modify.evidence import Evidence
from .guard import (
    ConceptCandidate,
    ConceptVerdict,
    _json_number,
    _number,
    classify_concept_candidate,
)

POLYNOMIAL_VERDICT = "not_invention_polynomial_explanation"


def _validate_max_degree(value: object) -> int:
    """docs/0133 §1.3：仅接受 int >= 2（bool 拒绝；d=1 已由 S4 覆盖）。"""
    if type(value) is not int or value < 2:
        raise ValueError(f"max_degree 必须是 >=2 的 int: {value!r}")
    return value


def _solve_vandermonde(
    points: list[tuple[Fraction, Fraction]], degree: int
) -> list[Fraction]:
    """精确 Gauss-Jordan 求解过 degree+1 个互异 x 点的次数 <= degree 多项式。

    返回系数 [c0, c1, ..., c_degree]（升幂序）。x 互异保证 Vandermonde 非奇异。
    """
    size = degree + 1
    rows: list[list[Fraction]] = []
    for x, y in points:
        rows.append([x ** k for k in range(size)] + [y])
    for col in range(size):
        pivot = -1
        for r in range(col, size):
            if rows[r][col] != 0:
                pivot = r
                break
        if pivot < 0:
            raise ValueError("Vandermonde 矩阵奇异（x 必须互异）")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        inv = Fraction(1, 1) / rows[col][col]
        rows[col] = [v * inv for v in rows[col]]
        for r in range(size):
            if r != col and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [
                    rv - factor * cv for rv, cv in zip(rows[r], rows[col])
                ]
    return [rows[r][size] for r in range(size)]


def _polynomial_reachable(
    original: CausalIR,
    target: str,
    heldout: tuple[Evidence, ...],
    max_degree: int,
) -> tuple[bool, dict[str, object]]:
    """S4b（docs/0133 §1.2）：既有变量是否能用 <=max_degree 次多项式全解释目标。

    反恒真门槛：n < max_degree+2 时拒绝排除——n <= d+1 个互异点永远存在
    精确插值，此时"拟合成功"不构成证伪。
    """
    if len(heldout) < max_degree + 2:
        return False, {}
    observed: set[str] | None = None
    for item in heldout:
        keys = set(item.observations)
        observed = keys if observed is None else (observed & keys)
    if not observed:
        return False, {}
    existing = {node.nid for node in original.nodes}
    variables = sorted(
        name for name in observed if name != target and name in existing
    )
    ordered = tuple(sorted(heldout, key=lambda item: item.eid))
    for variable in variables:
        points: list[tuple[Fraction, Fraction]] = []
        for item in ordered:
            if variable not in item.observations or target not in item.expected:
                raise ValueError(
                    f"留出证据 {item.eid!r} 缺少 {variable!r} 观测或目标期望值"
                )
            points.append(
                (
                    _number(item.observations[variable], f"留出观测[{item.eid}]"),
                    _number(item.expected[target], f"留出期望[{item.eid}]"),
                )
            )
        xs = [p[0] for p in points]
        if len(set(xs)) != len(xs):
            continue
        fit_points = sorted(points, key=lambda p: p[0])[: max_degree + 1]
        coeffs = _solve_vandermonde(fit_points, max_degree)
        if all(
            sum(c * (x ** k) for k, c in enumerate(coeffs)) == y
            for x, y in points
        ):
            return True, {
                "polynomial_witness": {
                    "variable": variable,
                    "coefficients": [_json_number(c) for c in coeffs],
                    "max_degree": max_degree,
                }
            }
    return False, {}


def classify_with_polynomial_gate(
    original: CausalIR,
    candidate: ConceptCandidate,
    materialized: CausalIR,
    proposal_evidence: Iterable[Evidence],
    heldout: Iterable[Evidence],
    max_degree: int,
) -> ConceptVerdict:
    """docs/0133 §1.1：旧判词原样携带，仅 restricted 触发 S4b。"""
    _validate_max_degree(max_degree)
    holds = tuple(heldout)
    verdict = classify_concept_candidate(
        original, candidate, materialized, proposal_evidence, holds
    )
    if verdict.verdict != "concept_candidate_restricted":
        return verdict
    reachable, details = _polynomial_reachable(
        original, candidate.rewire_target, holds, max_degree
    )
    if reachable:
        return ConceptVerdict(POLYNOMIAL_VERDICT, dict(verdict.checks), details)
    merged = dict(verdict.details)
    merged["s4b_polynomial_reachable"] = False
    merged["max_degree"] = max_degree
    return ConceptVerdict("concept_candidate_restricted", dict(verdict.checks), merged)


__all__ = [
    "POLYNOMIAL_VERDICT",
    "classify_with_polynomial_gate",
]
