"""M5-82：由分解操作内生产出的结构（docs/0165）。

本模块**不使用任何预置的形态名称或切分网格**。它只做一件事：当一条解释在所有证据上
失败时，把证据点按位置切成两半，各自用既有拟合原语解释，再用既有 `If` 条件组合。

不引入新算子（只用 OP_ARITY 内已有者与 If），不预置切分点（切分点由证据位置算出）。
"""
from __future__ import annotations

from fractions import Fraction

from ..ir.expr import If, Lit, Op, Var
from ..ir.graph import CausalIR
from ..modify.evidence import Evidence
from ..modify.propose import CandidatePatch


def _points(evidence):
    """抽取 (x, y) 点集；x 取主输入，y 取 expected['y']。"""
    pts = []
    for item in evidence:
        if not isinstance(item, Evidence):
            continue
        obs = item.observations
        exp = item.expected
        if len(obs) != 1 or "y" not in exp:
            continue
        (var, x), = obs.items()
        pts.append((Fraction(x), Fraction(exp["y"]), var))
    return pts


def candidate_splits(evidence):
    """候选切分点：证据横坐标的内部整数位置。

    规则：对排序去重后的横坐标 xs，取 {x_i + 1 : x_i ∈ xs, x_i + 1 < max(xs)}。
    完全由证据位置决定，无预置网格。
    """
    pts = _points(evidence)
    if len(pts) < 2:
        return []
    xs = sorted({p[0] for p in pts})
    if len(xs) < 2:
        return []
    hi = xs[-1]
    out = []
    for x in xs:
        cand = x + 1
        if cand < hi or cand == hi:
            if xs[0] < cand <= hi:
                out.append(cand)
    return sorted(set(out))


def should_decompose(graph, evidence, *, failure_reason: str) -> bool:
    """是否需要分解：仅在"解释力失败"且存在 >=2 条反例型证据时。

    其余失败原因（覆盖退化、预算超限、形状门控）一律不触发。
    """
    if failure_reason != "counterexample_not_explained":
        return False
    counters = [e for e in evidence if getattr(e, "role", None) == "counterexample"]
    if len(counters) < 2:
        return False
    return len(candidate_splits(evidence)) >= 1


def _fit_linear(pts, var):
    """用两点的既有原语拟合 y = m*x + c（Fraction 精确）。

    一点时退化为常数；零点为 None。
    """
    if not pts:
        return None
    if len(pts) == 1:
        y = pts[0][1]
        return (Fraction(0), y)
    (x1, y1, _v), (x2, y2, _v2) = pts[0], pts[1]
    if x1 == x2:
        return None
    m = (y2 - y1) / (x2 - x1)
    c = y1 - m * x1
    return (m, c)


def _linear_expr(m, c, var):
    """把 (m,c) 转成白名单表达式 m*x + c，尽量用整数。"""
    def lit(v):
        return Lit(int(v)) if Fraction(v).denominator == 1 else Lit(float(v))

    mx = Op("mul", (Var(var), lit(m))) if m != 0 else Lit(0)
    if c == 0 and m != 0:
        return mx
    return Op("add", (mx, lit(c)))


def decompose(graph, evidence):
    """对每个候选切分点，产出 If(lt(x, τ), 左解释, 右解释) 形式候选。

    返回 CandidatePatch 元组（顺序：切分点升序）。不读取任何世界真值。
    """
    if type(graph) is not CausalIR:
        raise TypeError("decompose 仅接受 CausalIR")
    pts = _points(evidence)
    if not pts:
        return ()
    var = pts[0][2]
    splits = candidate_splits(evidence)
    out = []
    for tau in splits:
        left = [p for p in pts if p[0] < tau]
        right = [p for p in pts if p[0] >= tau]
        lf = _fit_linear(left, var)
        rf = _fit_linear(right, var)
        if lf is None or rf is None:
            continue
        body = If(
            Op("lt", (Var(var), Lit(int(tau)))),
            _linear_expr(lf[0], lf[1], var),
            _linear_expr(rf[0], rf[1], var),
        )
        out.append(CandidatePatch(f"decompose_at_{int(tau)}", "y", body))
    return tuple(out)


__all__ = ["candidate_splits", "decompose", "should_decompose"]