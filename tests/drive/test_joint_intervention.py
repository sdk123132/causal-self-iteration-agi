"""C2d 联合干预/交互模型契约（先红后绿）。"""
from __future__ import annotations

import numpy as np
import pytest

from causal_rsi.drive.joint_intervention import (
    JointLinearLearner,
    joint_candidates,
    sequential_candidates,
)

GRID9 = np.array([-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
Q = np.array([-0.08, -0.04, 0.0, 0.04, 0.08])


def _truth(x1, x2, a1=1.1, a2=-0.9, g=0.7, y0=0.1):
    return y0 + a1 * x1 + a2 * x2 + g * x1 * x2


def test_interaction_identified_with_joint_data():
    m = JointLinearLearner(prior_precision=1e-8, noise_variance=1e-8)
    pairs = np.array([[-0.8, -0.8], [-0.8, 0.8], [0.8, -0.8], [0.8, 0.8], [0.0, 0.0]])
    m.fit(pairs, _truth(pairs[:, 0], pairs[:, 1]))
    pred = m.predict_features(m.target_features("Q12", Q + 0.2))
    assert np.allclose(pred, _truth(Q + 0.2, Q + 0.2), atol=1e-6)


def test_sequential_data_cannot_identify_interaction():
    m = JointLinearLearner()
    axis = np.array([[-0.8, 0.0], [0.8, 0.0], [0.0, -0.8], [0.0, 0.8]])
    m.fit(axis, _truth(axis[:, 0], axis[:, 1]))
    feats = m.target_features("Q12", np.array([0.8, 0.9, 1.0]))
    before = float(np.sum(m.predictive_variance(feats)))
    after = float(np.sum(m.predictive_variance_after(np.array([0.8, 0.8]), feats)))
    assert after < before * 0.5  # 联合点显著降低 Q12 不确定性


def test_choose_next_maximises_total_variance_reduction():
    m = JointLinearLearner()
    axis = np.array([[-0.8, 0.0], [0.8, 0.0], [0.0, -0.8], [0.0, 0.8]])
    m.fit(axis, _truth(axis[:, 0], axis[:, 1]))
    feats = [m.target_features(k, Q) for k in ("Q1", "Q2", "Q12")]
    cand = np.array([[a, b] for a in GRID9 for b in GRID9])
    choice = m.choose_next(cand, feats)
    best = -np.inf
    for pair in cand:
        score = 0.0
        for F in feats:
            score += float(np.sum(m.predictive_variance(F))) - float(np.sum(m.predictive_variance_after(pair, F)))
        best = max(best, score)
    assert choice["score"] == pytest.approx(best, rel=0, abs=1e-9)


def test_joint_choice_uses_both_variables():
    m = JointLinearLearner()
    axis = np.array([[-0.8, 0.0], [0.8, 0.0], [0.0, -0.8], [0.0, 0.8]])
    m.fit(axis, _truth(axis[:, 0], axis[:, 1]))
    feats = [m.target_features(k, Q) for k in ("Q1", "Q2", "Q12")]
    cand = np.array([[a, b] for a in GRID9 for b in GRID9 if not (a == 0 or b == 0)])
    choice = m.choose_next(cand, feats)
    assert choice["pair"][0] != 0 and choice["pair"][1] != 0


def test_reload_exact(tmp_path):
    m = JointLinearLearner()
    pairs = np.array([[-0.8, 0.0], [0.8, 0.0], [0.0, -0.8], [0.0, 0.8], [0.4, 0.6]])
    m.fit(pairs, _truth(pairs[:, 0], pairs[:, 1]))
    path = tmp_path / "joint.json"
    m.save_json(path)
    r = JointLinearLearner.from_json(path)
    feats = m.target_features("Q12", Q)
    assert np.array_equal(m.predict_features(feats), r.predict_features(feats))


def test_rejects_invalid():
    m = JointLinearLearner()
    with pytest.raises(ValueError):
        m.fit(np.array([]).reshape(0, 2), np.array([]))
    m.fit(np.array([[-0.8, 0.0], [0.8, 0.0]]), _truth(np.array([-0.8, 0.8]), np.array([0.0, 0.0])))
    with pytest.raises(ValueError):
        m.choose_next(np.zeros((0, 2)), [m.target_features("Q1", Q)])
    with pytest.raises(ValueError):
        m.target_features("Q9", Q)


def test_joint_candidates_include_both_nonzero():
    jc = joint_candidates(GRID9)
    assert any(abs(a) > 0 and abs(b) > 0 for a, b in jc)
    sc = sequential_candidates(GRID9)
    assert all((a == 0) or (b == 0) for a, b in sc)


def test_update_changes_posterior():
    m = JointLinearLearner()
    axis = np.array([[-0.8, 0.0], [0.8, 0.0], [0.0, -0.8], [0.0, 0.8]])
    m.fit(axis, _truth(axis[:, 0], axis[:, 1]))
    before = m.predict_features(m.target_features("Q12", np.array([0.8, 0.9])))
    m.update(np.array([0.8, 0.8]), float(_truth(0.8, 0.8)))
    after = m.predict_features(m.target_features("Q12", np.array([0.8, 0.9])))
    assert not np.array_equal(before, after)
