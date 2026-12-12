"""D-0b 选择性预测模块契约。"""
from __future__ import annotations
import numpy as np
import pytest
from causal_rsi.drive.selective_prediction import bootstrap_predict, selective_metrics


def test_bootstrap_predict_shapes():
    rng = np.random.default_rng(0)
    x1 = rng.uniform(-1, 1, 20); x2 = np.zeros(20); m1 = np.ones(20); m2 = np.zeros(20)
    y = 2 * x1 + 1 + rng.normal(0, 0.02, 20)
    q = np.array([-1.0, 0.0, 1.0])
    mean, var = bootstrap_predict(x1, x2, m1, m2, y, q, q, B=8, seed=1)
    assert mean.shape == (3,) and var.shape == (3,)
    assert np.all(np.isfinite(mean)) and np.all(var >= 0)
    assert np.any(var > 0)


def test_selective_metrics_detects_informative_uncertainty():
    rng = np.random.default_rng(2)
    err = rng.lognormal(0.0, 1.5, 500)
    unc = err + rng.normal(0, 0.02, 500)  # 高误差高不确定性
    m = selective_metrics(unc, err, seed=3)
    assert m["S1"] and m["S3"]
    assert m["risk_kept"] < m["risk_all"]


def test_selective_metrics_uninformative():
    rng = np.random.default_rng(4)
    err = rng.uniform(0, 1, 500)
    unc = rng.uniform(0, 1, 500)
    m = selective_metrics(unc, err, seed=5)
    assert not m["S1"]


def test_selective_rejects_shapes():
    with pytest.raises(ValueError):
        selective_metrics([1, 2], [1.0])