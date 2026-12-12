"""C2a 主动查询学习器契约。"""
from __future__ import annotations

import numpy as np
import pytest

from causal_rsi.drive.active_causal import ActiveCausalLearner


def _learner():
    model = ActiveCausalLearner(prior_precision=1.0, noise_variance=0.0004)
    x = np.array([-0.8, 0.8])
    model.fit(x, np.tanh(2.0 * x))
    return model


def test_active_choice_maximises_target_variance():
    model = _learner()
    candidates = np.linspace(-1.0, 1.0, 41)
    targets = np.array([0.2, 0.24, 0.28])
    chosen = model.choose_next(candidates, targets)
    observed = set(np.round(model._x, 12).tolist())
    available = [value for value in candidates if round(float(value), 12) not in observed]
    current = float(np.sum(model.predictive_variance(targets)))
    scores = {
        value: current - float(np.sum(model.predictive_variance_after(value, targets)))
        for value in available
    }
    assert scores[chosen] == max(scores.values())


def test_update_reduces_target_variance_and_persists(tmp_path):
    model = _learner()
    targets = np.array([0.2, 0.25, 0.3])
    before = float(np.sum(model.predictive_variance(targets)))
    chosen = model.choose_next(np.linspace(-1.0, 1.0, 41), targets)
    model.update(chosen, float(np.tanh(2.0 * chosen)))
    after = float(np.sum(model.predictive_variance(targets)))
    assert after < before
    path = tmp_path / "active.json"
    model.save_json(path)
    restored = ActiveCausalLearner.from_json(path)
    assert np.array_equal(model.predict(targets), restored.predict(targets))
    assert np.array_equal(
        model.predictive_variance(targets), restored.predictive_variance(targets)
    )


def test_active_rejects_invalid_inputs():
    model = _learner()
    with pytest.raises(ValueError):
        model.fit([], [])
    with pytest.raises(ValueError):
        model.update(np.nan, 0.0)
    with pytest.raises(ValueError):
        model.choose_next([], np.array([0.0]))
    with pytest.raises(ValueError):
        model.choose_next(np.linspace(-1, 1, 5), np.array([]))
