from __future__ import annotations

import numpy as np
import pytest

from causal_rsi.drive.piecewise_propose import piecewise_ast_budget, propose_piecewise
from causal_rsi.ir.expr import expr_from_dict, expr_to_dict


def _piecewise_data(t=0.3, k1=2.0, c1=1.0, k2=5.0, n=21):
    xs = np.linspace(0.0, 1.0, n)
    ys = np.where(xs < t, k1 * xs + c1, k1 * t + c1 + k2 * (xs - t))
    return list(zip([float(v) for v in xs], [float(v) for v in ys]))


def test_piecewise_recovers_kink_and_segments():
    pts = _piecewise_data()
    out = propose_piecewise(pts, "y", "x")
    assert out is not None, "分段数据应可拟合"
    cand, info = out
    assert abs(info["t"] - 0.3) < 0.08
    assert abs(info["k1"] - 2.0) < 0.15
    assert abs(info["k2"] - 5.0) < 0.2
    assert info["mse"] < 1e-3


def test_piecewise_beats_single_affine():
    pts = _piecewise_data()
    _, info = propose_piecewise(pts, "y", "x")
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    A = np.stack([xs, np.ones_like(xs)], axis=1)
    sol, *_ = np.linalg.lstsq(A, ys, rcond=None)
    affine_rss = float(np.sum((ys - A @ sol) ** 2))
    assert info["rss"] < 0.1 * affine_rss


def test_piecewise_body_serialization_roundtrip():
    pts = _piecewise_data()
    cand, _ = propose_piecewise(pts, "y", "x")
    body = cand.body
    roundtrip = expr_from_dict(expr_to_dict(body))
    assert roundtrip == body
    assert cand.target == "y"
    assert cand.candidate_id == "piecewise_fit"


def test_piecewise_insufficient_points_returns_none():
    assert propose_piecewise([(0.1, 1.0), (0.2, 1.5)], "y", "x") is None


def test_piecewise_budget_shape():
    budget = piecewise_ast_budget()
    assert budget["max_total_ops"] >= 5
    assert budget["max_total_ast_nodes"] >= 15
