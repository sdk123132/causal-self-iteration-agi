"""C2b 双变量/双目标主动选择契约（先红后绿）。"""
from __future__ import annotations

import numpy as np
import pytest

from causal_rsi.drive.active_variable import (
    FIXED_SEQUENCE,
    DualTargetActiveLearner,
    fixed_sequence,
)


def _learner():
    model = DualTargetActiveLearner(prior_precision=1.0, noise_variance=0.0004)
    x = np.array([-0.8, 0.8])
    model.fit(x, np.tanh(2.0 * x), x, 0.3 * np.tanh(1.7 * x))
    return model


def test_choose_next_maximises_marginal_variance_reduction():
    model = _learner()
    grid = np.linspace(-1.0, 1.0, 41)
    qx = np.array([-0.04, 0.0, 0.04])
    qz = np.array([0.1, 0.14, 0.18])
    choice = model.choose_next(grid, grid, qx, qz)
    obs_x = set(np.round(model.x_learner._x, 12).tolist())
    obs_z = set(np.round(model.z_learner._x, 12).tolist())
    vx0 = float(np.sum(model.x_learner.predictive_variance(qx)))
    vz0 = float(np.sum(model.z_learner.predictive_variance(qz)))
    best = None
    scores = []
    for value in grid:
        if round(float(value), 12) in obs_x:
            continue
        s = vx0 - float(np.sum(model.x_learner.predictive_variance_after(value, qx)))
        scores.append(("X", float(value), s))
        best = s if best is None else max(best, s)
    for value in grid:
        if round(float(value), 12) in obs_z:
            continue
        s = vz0 - float(np.sum(model.z_learner.predictive_variance_after(value, qz)))
        scores.append(("Z", float(value), s))
        best = s if best is None else max(best, s)
    assert choice["variable"] in ("X", "Z")
    assert choice["score"] == pytest.approx(best, rel=0, abs=1e-15)
    assert (choice["variable"], pytest.approx(choice["value"])) in [
        (v, pytest.approx(x)) for v, x, _ in scores
    ] or any(v == choice["variable"] and abs(x - choice["value"]) < 1e-12 for v, x, _ in scores)


def test_update_only_selected_posterior():
    model = _learner()
    qz = np.array([0.1, 0.2, 0.3])
    before_pred = model.z_learner.predict(qz).copy()
    before_var = model.z_learner.predictive_variance(qz).copy()
    qx = np.array([0.1, 0.2, 0.3])
    old_x_pred = model.x_learner.predict(qx).copy()
    model.update("X", 0.1, float(np.tanh(2.0 * 0.1)))
    assert np.array_equal(model.z_learner.predict(qz), before_pred)
    assert np.array_equal(model.z_learner.predictive_variance(qz), before_var)
    assert not np.array_equal(model.x_learner.predict(qx), old_x_pred)
    with pytest.raises(ValueError):
        model.update("Y", 0.1, 0.2)


def test_predict_and_reload_exact(tmp_path):
    model = _learner()
    model.update("Z", 0.1, 0.05)
    qx = np.array([-0.1, 0.0, 0.1])
    qz = np.array([0.05, 0.1, 0.15])
    path = tmp_path / "dual.json"
    model.save_json(path)
    restored = DualTargetActiveLearner.from_json(path)
    assert np.array_equal(model.predict("X", qx), restored.predict("X", qx))
    assert np.array_equal(model.predict("Z", qz), restored.predict("Z", qz))
    assert np.array_equal(
        model.x_learner.predictive_variance(qx),
        restored.x_learner.predictive_variance(qx),
    )


def test_fixed_sequence_independent_of_targets():
    a = fixed_sequence(np.array([-0.2, 0.0, 0.2]), np.array([0.4, 0.5, 0.6]))
    b = fixed_sequence(np.array([0.6, 0.7, 0.8]), np.array([-0.6, -0.5, -0.4]))
    assert a == b == FIXED_SEQUENCE
    assert len(FIXED_SEQUENCE) == 6
    assert [v for v, _ in FIXED_SEQUENCE] == ["X", "Z", "X", "Z", "X", "Z"]


def test_rejects_invalid_inputs():
    model = _learner()
    with pytest.raises(ValueError):
        model.choose_next([], np.linspace(-1, 1, 5), np.array([0.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        model.choose_next(np.linspace(-1, 1, 5), np.linspace(-1, 1, 5), np.array([]), np.array([0.0]))
    with pytest.raises(ValueError):
        model.update("X", np.nan, 0.0)
    with pytest.raises(ValueError):
        model.predict("Q", np.array([0.0]))
