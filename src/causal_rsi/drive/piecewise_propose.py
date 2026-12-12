"""S1（0699）：piecewise(If) 受限候选生成——独立模块，不改进现有 `propose`。

从多点 (x,y) 拟合分段线性 `If(lt(x,t), line1(x), line2(x))`，返回 `CandidatePatch`。
四关接受性（含预算）由调用方用显式 `ValidationConfig` 评估（S2）。本模块不做闭环、不改主 propose。
"""
from __future__ import annotations

import numpy as np

from ..ir.expr import If, Lit, Op, Var
from ..modify.propose import CandidatePatch


def _fit_line(xs, ys):
    A = np.stack([xs, np.ones_like(xs)], axis=1)
    sol, *_ = np.linalg.lstsq(A, ys, rcond=None)
    k, c = float(sol[0]), float(sol[1])
    pred = A @ sol
    rss = float(np.sum((ys - pred) ** 2))
    return k, c, rss


def _line_expr(input_id, k, c):
    return Op("add", (Op("mul", (Var(input_id), Lit(k))), Lit(c)))


def propose_piecewise(points, target_id, input_id, *, t_grid=None, min_seg=2):
    """拟合 piecewise 线性候选。

    points: 可迭代 (x, y) 数值对。
    返回 (CandidatePatch, info_dict)；若点数不足或不可分返回 None。
    info 含折点 t、两段斜率截距 (k1,c1,k2,c2)、总 RSS、MSE。
    """
    pts = sorted((float(x), float(y)) for x, y in points)
    if len(pts) < 2 * int(min_seg):
        return None
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    if t_grid is None:
        lo, hi = float(xs.min()), float(xs.max())
        t_grid = np.linspace(lo, hi, 25)
    best = None
    for t in t_grid:
        left = xs < float(t)
        right = ~left
        if left.sum() < min_seg or right.sum() < min_seg:
            continue
        k1, c1, r1 = _fit_line(xs[left], ys[left])
        k2, c2, r2 = _fit_line(xs[right], ys[right])
        rss = r1 + r2
        if best is None or rss < best[0]:
            best = (rss, float(t), k1, c1, k2, c2)
    if best is None:
        return None
    rss, t, k1, c1, k2, c2 = best
    body = If(
        Op("lt", (Var(input_id), Lit(t))),
        _line_expr(input_id, k1, c1),
        _line_expr(input_id, k2, c2),
    )
    candidate = CandidatePatch("piecewise_fit", target_id, body)
    info = {"t": t, "k1": k1, "c1": c1, "k2": k2, "c2": c2,
            "rss": rss, "mse": rss / max(len(pts), 1), "n": len(pts)}
    return candidate, info


def piecewise_ast_budget():
    """piecewise 候选所需的最小 AST 预算（If(lt(x,t), k1*x+c1, k2*x+c2)）。"""
    # ops: lt(1) + mul(2) + mul(2) = 5；节点: If+... 约 15；单节点约 15
    return {"max_total_ast_nodes": 24, "max_node_ast_nodes": 16, "max_total_ops": 8}


__all__ = ["propose_piecewise", "piecewise_ast_budget"]
