"""C2b-v2 效应证据加权变量选择契约（先红后绿）。"""
from __future__ import annotations

import numpy as np
import pytest

from causal_rsi.drive.active_variable import DualTargetActiveLearner

GRID = np.linspace(-1.0, 1.0, 41)
QX = np.array([-0.04, 0.0, 0.04])
QZ = np.array([-0.04, 0.0, 0.04])


def _model(effective="X"):
    model = DualTargetActiveLearner(prior_precision=1.0, noise_variance=0.0004)
    x = np.array([-0.8, 0.8])
    if effective == "X":
        yx, yz = np.tanh(2.0 * x), np.full_like(x, 0.3)
    else:
        yx, yz = np.full_like(x, 0.3), np.tanh(2.0 * x)
    model.fit(x, yx, x, yz)
    return model


def test_effect_evidence_distinguishes_effective_from_flat():
    model = _model("X")
    assert model.effect_evidence("X") > 10.0
    assert model.effect_evidence("Z") < 10.0
    assert model.effect_evidence("X") > model.effect_evidence("Z")
    with pytest.raises(ValueError):
        model.effect_evidence("Y")


def test_coverage_rule_fills_support_first():
    model = _model("X")
    first = model.choose_next_evidence(GRID, GRID, QX, QZ, min_support=3)
    assert first["variable"] == "X"
    model.update("X", first["value"], float(np.tanh(2.0 * first["value"])))
    second = model.choose_next_evidence(GRID, GRID, QX, QZ, min_support=3)
    assert second["variable"] == "Z"
    model.update("Z", second["value"], 0.3)
    third = model.choose_next_evidence(GRID, GRID, QX, QZ, min_support=3)
    assert len(model.x_learner._x) == 3 and len(model.z_learner._x) == 3
    assert third["variable"] in ("X", "Z")


def test_evidence_concentrates_on_effective_variable():
    model = _model("X")
    logs = []
    for _ in range(6):
        choice = model.choose_next_evidence(GRID, GRID, QX, QZ, cap=25.0, min_support=3)
        var, val = choice["variable"], choice["value"]
        if var == "X":
            model.update("X", val, float(np.tanh(2.0 * val)))
        else:
            model.update("Z", val, 0.3)
        logs.append(var)
    assert logs.count("X") >= 5
    assert logs.count("Z") <= 1


def test_evidence_choice_maximises_weighted_score():
    model = _model("X")
    # 先补到各 3 点，进入证据驱动阶段
    for target in ("X", "Z"):
        c = model.choose_next_evidence(GRID, GRID, QX, QZ, min_support=3)
        assert c["variable"] == target
        model.update(target, c["value"], float(np.tanh(2.0 * c["value"])) if target == "X" else 0.3)
    choice = model.choose_next_evidence(GRID, GRID, QX, QZ, cap=25.0, min_support=3)
    wx = 1.0 + min(model.effect_evidence("X"), 25.0)
    wz = 1.0 + min(model.effect_evidence("Z"), 25.0)
    assert choice["weights"]["X"] == pytest.approx(wx)
    assert choice["weights"]["Z"] == pytest.approx(wz)
    obs_x = set(np.round(model.x_learner._x, 12).tolist())
    obs_z = set(np.round(model.z_learner._x, 12).tolist())
    vx0 = float(np.sum(model.x_learner.predictive_variance(QX)))
    vz0 = float(np.sum(model.z_learner.predictive_variance(QZ)))
    best = -np.inf
    for v in GRID:
        if round(float(v), 12) in obs_x:
            continue
        best = max(best, (vx0 - float(np.sum(model.x_learner.predictive_variance_after(v, QX)))) * wx)
    for v in GRID:
        if round(float(v), 12) in obs_z:
            continue
        best = max(best, (vz0 - float(np.sum(model.z_learner.predictive_variance_after(v, QZ)))) * wz)
    assert choice["score"] == pytest.approx(best, rel=0, abs=1e-9)


def test_evidence_rejects_invalid_inputs():
    model = _model("X")
    with pytest.raises(ValueError):
        model.choose_next_evidence([], GRID, QX, QZ)
    with pytest.raises(ValueError):
        model.choose_next_evidence(GRID, GRID, np.array([]), QZ)
