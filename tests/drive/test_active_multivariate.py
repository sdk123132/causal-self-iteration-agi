"""C2c 多变量（3 干预变量）效应证据选择契约（先红后绿）。"""
from __future__ import annotations

import numpy as np
import pytest

from causal_rsi.drive.active_multivariate import (
    FIXED_SEQUENCE_3,
    MultiTargetActiveLearner,
    fixed_sequence,
)

GRID = np.linspace(-1.0, 1.0, 41)
VARS = ("X0", "X1", "X2")


def _targets():
    return {v: np.array([-0.04, 0.0, 0.04]) for v in VARS}


def _model(effective=("X0",)):
    m = MultiTargetActiveLearner(prior_precision=1.0, noise_variance=0.0004)
    init = np.array([-0.8, 0.8])
    points = {v: init for v in VARS}
    values = {}
    for i, v in enumerate(VARS):
        values[v] = np.tanh((2.0 + i) * init) if v in effective else np.full_like(init, 0.3 + i)
    m.fit(points, values)
    return m


def test_evidence_distinguishes_effective_from_flat():
    m = _model(("X0", "X2"))
    assert m.effect_evidence("X0") > 10.0
    assert m.effect_evidence("X1") < 10.0
    assert m.effect_evidence("X2") > 10.0
    with pytest.raises(ValueError):
        m.effect_evidence("X9")


def test_coverage_fills_each_variable_first():
    m = _model(("X0",))
    cand = {v: GRID for v in VARS}
    tg = _targets()
    order = []
    truth = {"X0": lambda q: np.tanh(2.0 * q), "X1": lambda q: 0.3, "X2": lambda q: 0.4}
    for _ in range(3):
        c = m.choose_next_evidence(cand, tg, min_support=3)
        order.append(c["variable"])
        m.update(c["variable"], c["value"], float(truth[c["variable"]](c["value"])))
    assert order == ["X0", "X1", "X2"]
    assert all(len(m.learners[v]._x) == 3 for v in VARS)


def test_evidence_concentrates_on_single_effective_var():
    m = _model(("X0",))
    cand = {v: GRID for v in VARS}
    tg = _targets()
    truth = {"X0": lambda q: np.tanh(2.0 * q), "X1": lambda q: 0.3, "X2": lambda q: 0.4}
    logs = []
    for _ in range(8):
        c = m.choose_next_evidence(cand, tg, cap=25.0, min_support=3)
        logs.append(c["variable"])
        m.update(c["variable"], c["value"], float(truth[c["variable"]](c["value"])))
    assert logs.count("X0") >= 6


def test_choice_maximises_weighted_score():
    m = _model(("X0", "X2"))
    cand = {v: GRID for v in VARS}
    tg = _targets()
    truth = {"X0": lambda q: np.tanh(2.0 * q), "X1": lambda q: 0.3, "X2": lambda q: np.tanh(3.0 * q)}
    for _ in range(3):
        c = m.choose_next_evidence(cand, tg, min_support=3)
        m.update(c["variable"], c["value"], float(truth[c["variable"]](c["value"])))
    choice = m.choose_next_evidence(cand, tg, cap=25.0, min_support=3)
    weights = {v: 1.0 + min(m.effect_evidence(v), 25.0) for v in VARS}
    assert choice["weights"] == pytest.approx(weights)
    best = -np.inf
    for v in VARS:
        obs = set(np.round(m.learners[v]._x, 12).tolist())
        base = float(np.sum(m.learners[v].predictive_variance(tg[v])))
        for value in GRID:
            if round(float(value), 12) in obs:
                continue
            s = (base - float(np.sum(m.learners[v].predictive_variance_after(value, tg[v])))) * weights[v]
            best = max(best, s)
    assert choice["score"] == pytest.approx(best, rel=0, abs=1e-9)


def test_fixed_sequence_shape():
    assert len(FIXED_SEQUENCE_3) == 8
    assert [v for v, _ in FIXED_SEQUENCE_3] == ["X0", "X1", "X2", "X0", "X1", "X2", "X0", "X1"]


def test_fixed_sequence_independent_of_targets():
    assert fixed_sequence(None) == FIXED_SEQUENCE_3
    assert fixed_sequence({"X0": np.array([0.9])}) == FIXED_SEQUENCE_3


def test_rejects_invalid():
    m = _model(("X0",))
    with pytest.raises(ValueError):
        m.choose_next_evidence({"X0": GRID}, _targets())
    with pytest.raises(ValueError):
        m.update("X9", 0.1, 0.1)
