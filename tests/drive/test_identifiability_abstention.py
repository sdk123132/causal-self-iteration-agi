"""D-0b 弃权模块契约（补齐 0658 披露的未测试 src）。"""
from __future__ import annotations
import numpy as np
import pytest
from causal_rsi.drive.identifiability_abstention import (
    FAMILIES, certificate_stat, cv_mse, cv_ranking, fit_predictor,
)

GRID = np.linspace(-2, 2, 32)


def _truth(fam):
    if fam == "linear":
        return lambda x: 1.2 * np.asarray(x) + 0.1
    if fam == "cubic":
        return lambda x: 0.9 * np.asarray(x) + 0.1 + 1.3 * np.asarray(x) ** 3
    if fam == "tanh":
        return lambda x: 1.0 * np.tanh(2.0 * np.asarray(x)) + 0.1
    return lambda x: np.full(np.shape(x), 0.2)


def test_fit_predictor_recovers_noiseless():
    for fam in FAMILIES:
        pred = fit_predictor(fam, GRID, _truth(fam)(GRID), b_min=0.05)
        # tanh 的 k 为网格近似，允许 1e-2；其余族精确
        tol = 0.01 if fam == "tanh" else 1e-8
        assert np.allclose(pred(GRID), _truth(fam)(GRID), atol=tol)


def test_cv_ranking_prefers_true_family():
    x = np.linspace(-2, 2, 32)
    y = _truth("cubic")(x) + np.random.default_rng(1).normal(0, 0.02, 32)
    rk = cv_ranking(x, y, b_min=0.05)
    assert rk["order"][0] == "cubic"
    assert rk["gap"] > 0


def test_certificate_stat_distinguishes():
    # 强三次在 R=2 与其余族远分离 → stat 大
    s_id = certificate_stat(_truth("cubic"), 2.0, 16, true_family="cubic", noise=0.02)
    assert s_id > 3
    # linear 在 R=0.3 与 cubic(b_min=0.05) 可拟合到噪声内 → stat 小
    f_lin = lambda x: 1.0 * np.asarray(x) + 0.1
    s_nid = certificate_stat(f_lin, 0.3, 16, true_family="linear", b_min=0.05, noise=0.02)
    assert s_nid < 3


def test_rejects_invalid():
    with pytest.raises(ValueError):
        fit_predictor("nope", np.array([1.0]), np.array([1.0]))