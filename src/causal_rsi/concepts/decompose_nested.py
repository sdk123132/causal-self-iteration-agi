"""M5-127：L2 专用构造器——双层 `If` ＋ 常数臂的局部常量折叠（docs/0219）。

纪律（`external_refs` §11）：
- **可验证等价**：`fold_arm` 只把 `add(Lit(0), Lit(c))` 折成 `Lit(c)`，语义不变。
- **局部化**：本模块**不被任何既有路径 import**，`decompose.py`／`_linear_expr` 一字不改。
- **沿用既有预算**：不新增复杂度罚项，四关照旧。

默认不被调用（无旗标，靠不可达性保证关闭态零影响）。
"""
from __future__ import annotations

from fractions import Fraction

from ..ir.expr import If, Lit, Op, Var
from ..ir.graph import CausalIR
from ..modify.evidence import Evidence
from ..modify.propose import CandidatePatch
from .decompose import _fit_linear, _linear_expr, _points, candidate_splits

_OUTER_NESTED = False


def fold_arm(fit: tuple[Fraction, Fraction], var: str):
    """常数臂折叠为单节点 `Lit`；带斜率的臂仍用既有 `_linear_expr`。"""
    slope, intercept = fit
    if slope == 0:
        if Fraction(intercept).denominator == 1:
            return Lit(int(intercept))
        return Lit(float(intercept))
    return _linear_expr(slope, intercept, var)


def decompose_nested(graph: CausalIR, evidence: tuple[Evidence, ...]) -> tuple[CandidatePatch, ...]:
    """按与 `decompose` 同源的切分规则，产出双层 `If` 候选（切分点升序）。"""
    if type(graph) is not CausalIR:
        raise TypeError("decompose_nested 仅接受 CausalIR")
    points = _points(evidence)
    if len(points) < 3:
        return ()
    var = points[0][2]
    out = []
    for outer in candidate_splits(evidence):
        left1 = [p for p in points if p[0] < outer]
        right1 = [p for p in points if p[0] >= outer]
        if not left1 or not right1:
            continue
        left_fit = _fit_linear(left1, var)
        if left_fit is None:
            continue
        xs = sorted({p[0] for p in right1})
        for inner in sorted({x + 1 for x in xs if xs[0] < x + 1 <= xs[-1]}):
            mid = [p for p in right1 if p[0] < inner]
            right2 = [p for p in right1 if p[0] >= inner]
            if not mid or not right2:
                continue
            mid_fit = _fit_linear(mid, var)
            right_fit = _fit_linear(right2, var)
            if mid_fit is None or right_fit is None:
                continue
            inner_body = If(
                Op("lt", (Var(var), Lit(int(inner)))),
                fold_arm(mid_fit, var),
                fold_arm(right_fit, var),
            )
            body = If(
                Op("lt", (Var(var), Lit(int(outer)))),
                fold_arm(left_fit, var),
                inner_body,
            )
            out.append(CandidatePatch(f"l2_{int(outer)}_{int(inner)}", "y", body))
    return tuple(out)


__all__ = ["decompose_nested", "fold_arm"]
