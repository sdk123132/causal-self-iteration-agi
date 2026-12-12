"""D-0a 干预迁移模块契约。"""
from __future__ import annotations

import numpy as np
import pytest

from causal_rsi.drive.intervention_transfer import (
    build_intervention_data,
    design_inter,
    design_obs,
    fit_intervention,
    fit_observation,
    predict_do,
    predict_obs,
    ridge_fit,
    sample_family,
)


def test_ridge_recovers_polynomial():
    x = np.linspace(-2, 2, 30)
    D = design_obs(x, np.zeros_like(x))
    y = 1.0 + 2.0 * x + 0.5 * x ** 3
    w = ridge_fit(D, y)
    assert np.allclose(design_obs(x, np.zeros_like(x)) @ w, y, atol=1e-8)


def test_intervention_mask_zeroes_nonintervened_terms():
    D = design_inter(np.array([1.0]), np.array([1.0]), np.array([1.0]), np.array([0.0]))
    assert D[0, 0] == 1.0
    assert D[0, 1:4].tolist() == [1.0, 1.0, 1.0]
    assert D[0, 4:].tolist() == [0.0, 0.0, 0.0]


def test_build_intervention_data_flags():
    rng = np.random.default_rng(1)
    f = lambda x: np.asarray(x)
    x1, x2, m1, m2, y = build_intervention_data(f, f, [0.1, 0.2], [-0.1, -0.2], rng, n_obs=4)
    assert len(y) == 2 + 2 + 4
    assert int(np.sum(m1)) == 2 and int(np.sum(m2)) == 2
    assert np.all((m1 == 0) | (m1 == 1)) and np.all((m2 == 0) | (m2 == 1))


def test_intervention_beats_observation_confounded():
    rng = np.random.default_rng(7)
    f1 = lambda x: 1.2 * np.asarray(x) + 0.1 + 0.8 * np.asarray(x) ** 3
    f2 = lambda x: -0.9 * np.tanh(2.0 * np.asarray(x)) + 0.1
    x1o, x2o, yo = [], [], []
    base = rng.uniform(-2, 2, 24)
    x2v = 0.8 * base + rng.normal(0, 0.1, 24)
    yv = f1(base) + f2(x2v) + rng.normal(0, 0.02, 24)
    w_obs = fit_observation(base, x2v, yv)
    vals = np.linspace(-2, 2, 8)
    x1, x2, m1, m2, y = build_intervention_data(f1, f2, vals, vals, np.random.default_rng(8))
    w_int = fit_intervention(x1, x2, m1, m2, y)
    g = np.array([-1.5, 0.0, 1.5])
    q1, q2 = np.meshgrid(g, g)
    q1, q2 = q1.ravel(), q2.ravel()
    truth = f1(q1) + f2(q2)
    e_int = float(np.mean((predict_do(w_int, q1, q2) - truth) ** 2))
    e_obs = float(np.mean((predict_obs(w_obs, q1, q2) - truth) ** 2))
    assert e_int < e_obs


def test_sample_family_shapes():
    rng = np.random.default_rng(3)
    for _ in range(20):
        name, fn = sample_family(rng)
        assert name in ("linear", "cubic", "tanh", "constant")
        assert np.all(np.isfinite(fn(np.array([-1.0, 0.0, 1.0]))))
