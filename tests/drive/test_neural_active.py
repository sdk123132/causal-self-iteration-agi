"""C2' 神经活跃模块契约（C1 冻结权重加载、族拟合、候选后验、记录缓冲）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from causal_rsi.drive.causal_internalize import CausalInternalizationModel
from causal_rsi.drive.neural_active import FAMILIES, VariableBelief, _family_predict, _fit_family

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "results" / "0614_causal_internalize_final_weights_run1.json"
GRID = np.linspace(-1.0, 1.0, 25)


def _truth(family, x):
    if family == "linear":
        return 1.2 * x + 0.1
    if family == "cubic":
        return 1.2 * x + 0.1 + 0.8 * x ** 3
    if family == "tanh":
        return 1.1 * np.tanh(1.7 * x) + 0.1
    return np.full(np.shape(x), 0.1)


def test_family_fit_recovers_noiseless():
    for family in FAMILIES:
        y = _truth(family, GRID)
        fit = _fit_family(family, GRID, y)
        assert fit["rss"] < 1e-12
        assert np.allclose(_family_predict(fit, GRID), y, atol=1e-9)


def test_posterior_prefers_true_family():
    model = CausalInternalizationModel.from_json(WEIGHTS)
    rng = np.random.default_rng(200001)
    for family in ("linear", "tanh", "constant"):
        for _ in range(5):
            x = rng.uniform(-1, 1, 4)
            y = _truth(family, x) + rng.normal(0, 0.02, 4)
            belief = VariableBelief(model, noise_variance=0.02 ** 2, families=("linear", "tanh", "constant"))
            belief.set_observations(x, y)
            for v in rng.uniform(-0.8, 0.8, 6):
                belief.add_intervention(float(v), float(_truth(family, v)) + rng.normal(0, 0.02))
            p = belief.posterior()
            assert belief.families[int(np.argmax(p))] == family


def test_records_shape_and_flags():
    model = CausalInternalizationModel.from_json(WEIGHTS)
    belief = VariableBelief(model)
    belief.set_observations(np.array([-0.8, 0.8, 0.0, 0.2]), np.array([0.1, 0.2, 0.0, 0.05]))
    belief.add_intervention(0.4, 0.3)
    belief.add_intervention(-0.4, -0.1)
    rec = belief.records()
    assert rec.shape == (1, 12, 3)
    assert int(np.sum(rec[0, :, 2])) == 2
    assert np.all((rec[0, :, 2] == 0) | (rec[0, :, 2] == 1))


def test_predict_finite():
    model = CausalInternalizationModel.from_json(WEIGHTS)
    belief = VariableBelief(model)
    belief.set_observations(np.array([-0.8, 0.8, 0.0, 0.2]), np.array([0.1, 0.2, 0.0, 0.05]))
    pred, abstain = belief.predict(np.array([-0.5, 0.0, 0.5]))
    assert pred.shape == (3,) and np.all(np.isfinite(pred))
    assert abstain.shape == (3,) and np.all((abstain >= 0) & (abstain <= 1))


def test_rejects_invalid():
    model = CausalInternalizationModel.from_json(WEIGHTS)
    belief = VariableBelief(model)
    with pytest.raises(ValueError):
        belief.set_observations([], [])
    with pytest.raises(ValueError):
        VariableBelief(model, families=("nope",))
    with pytest.raises(ValueError):
        belief.add_intervention(np.nan, 0.0)


def test_disagreement_matches_weighted_variance():
    from causal_rsi.drive.neural_active import _family_predict

    model = CausalInternalizationModel.from_json(WEIGHTS)
    belief = VariableBelief(model, families=("linear", "tanh", "constant"))
    belief.set_observations(np.array([-0.8, 0.8, 0.0, 0.2]), np.array([0.1, 0.2, 0.0, 0.05]))
    value = 0.4
    p = belief.posterior()
    fits = belief.fits()
    preds = np.array([_family_predict(f, value) for f in fits])
    mean = float(np.sum(p * preds))
    expected = float(np.sum(p * (preds - mean) ** 2))
    assert belief.disagreement(value) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert belief.disagreement(value) >= 0.0
