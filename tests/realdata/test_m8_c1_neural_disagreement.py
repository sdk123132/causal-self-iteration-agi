"""0783 神经候选分歧读出的装置与判词契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_c1_neural_disagreement.py"
SPEC = importlib.util.spec_from_file_location("m8_c1_neural_disagreement", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_feature_layout_and_residuals_match_independent_labels():
    data = mod.c1.make_intervention_tasks(4, 783901, "ambiguous", "contract-amb")
    model = mod.c1.load_model()
    x = mod.build_features(model, data)
    assert x.shape == (4, 15)
    assert mod.FEATURE_NAMES[8:13] == [
        "n_survive", "candidate_D", "survive_0", "survive_1",
        "query_prediction_gap",
    ]
    assert np.all(x[:, 8] == 2.0)
    assert np.all(x[:, 9] == 1.0)
    assert np.all(x[:, 10:12] == 1.0)
    assert np.all(x[:, 13:] >= 0.0)


def test_identifiable_layout_has_single_survivor_and_zero_D():
    data = mod.c1.make_intervention_tasks(4, 783902, "identifiable", "contract-id")
    model = mod.c1.load_model()
    x = mod.build_features(model, data)
    assert np.all(x[:, 8] == 1.0)
    assert np.all(x[:, 9] == 0.0)
    # 幸存的是单一候选；另一候选在查询点的预测差仅作上下文，不是幸存集分歧。
    assert np.all(x[:, 10:12].sum(axis=1) == 1.0)


def test_standardize_uses_train_statistics_and_zero_variance_guard():
    train = np.array([[1.0, 5.0], [3.0, 5.0]])
    val = np.array([[5.0, 5.0]])
    scaled, mean, std = mod.standardize(train, val)
    assert mean.tolist() == pytest.approx([2.0, 5.0])
    assert std.tolist() == pytest.approx([1.0, 1.0])
    assert scaled[1][0].tolist() == pytest.approx([3.0, 0.0])  # val
    assert np.allclose(scaled[0], [[-1.0, 0.0], [1.0, 0.0]])  # train


def test_threshold_maximizes_recall_subject_to_false_abstain_limit():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.6, 0.4, 0.2])
    threshold, m = mod.select_threshold(y, p)
    # tau=.6 gives 2/2 recall and 0/2 false abstain; larger tau loses recall.
    assert threshold == pytest.approx(0.6)
    assert m["ambiguous_recall"] == 1.0
    assert m["identifiable_false_abstain"] == 0.0


def test_verdict_tree_distinguishes_fail_readout_and_pass():
    good = {"ambiguous_recall": 1.0, "identifiable_false_abstain": 0.0, "brier": 0.01}
    bad = {"ambiguous_recall": 0.5, "identifiable_false_abstain": 0.0, "brier": 0.2}
    assert mod.verdict_for(good, bad) == "NEURAL_DISAGREEMENT_PASS_SCOPED"
    assert mod.verdict_for(good, good) == "NEURAL_DISAGREEMENT_READOUT_ONLY"
    assert mod.verdict_for(bad, bad) == "NEURAL_DISAGREEMENT_FAIL"


def test_head_is_deterministic_and_fits_tiny_separable_batch():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    h1 = mod.train_head(x, y, 78301)
    p1, _ = h1.forward(x)
    h2 = mod.train_head(x, y, 78301)
    p2, _ = h2.forward(x)
    assert np.array_equal(p1, p2)
    assert h1.weight_digest() == h2.weight_digest()
    assert np.all(np.diff(p1) > 0)


def test_metrics_reject_missing_class_and_nonfinite_probability():
    with pytest.raises(mod.c1.ApparatusFailure):
        mod.metrics(np.array([1, 1]), np.array([0.2, 0.8]), 0.5)
    with pytest.raises(mod.c1.ApparatusFailure):
        mod.metrics(np.array([0, 1]), np.array([np.nan, 0.8]), 0.5)
