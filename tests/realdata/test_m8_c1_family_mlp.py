"""0795 直接族分布 MLP 的形状、确定性与判词契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_c1_family_mlp.py"
SPEC = importlib.util.spec_from_file_location("m8_c1_family_mlp", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_forward_probabilities_sum_to_one():
    model = mod.MLP(40, 5, 1)
    p, _ = model.forward(np.zeros((7, 40)))
    assert p.shape == (7, 5)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_training_is_deterministic_and_changes_weights():
    x = np.random.default_rng(2).normal(size=(20, 40))
    y = np.array([i % 5 for i in range(20)])
    w = np.ones(20)
    h1 = mod.MLP(40, 5, 79501)
    d0 = h1.digest()
    for _ in range(3):
        h1.train_step(x, y, w)
    h2 = mod.MLP(40, 5, 79501)
    for _ in range(3):
        h2.train_step(x, y, w)
    assert h1.digest() == h2.digest()
    assert h1.digest() != d0


def test_standardize_uses_train_statistics():
    xtr = np.array([[1.0, 4.0], [3.0, 4.0]])
    xte = np.array([[5.0, 4.0]])
    a, b, mu, sd = mod.standardize(xtr, xte)
    assert mu.tolist() == pytest.approx([2.0, 4.0])
    assert sd.tolist() == pytest.approx([1.0, 1.0])
    assert np.allclose(a, [[-1.0, 0.0], [1.0, 0.0]])
    assert np.allclose(b, [[3.0, 0.0]])


def test_verdict_tree():
    good = {"per_var_acc": 0.8, "min_recall": 0.5, "max_confusion_offdiag": 0.3,
            "joint_acc": 0.6, "brier_mean": 0.4, "entropy_mean": 0.8}
    pos = {"per_var_acc": 0.98}
    neg = {"mean_acc": 0.2}
    assert mod.verdict_for(good, pos, neg)[0] == "C1_FAMILY_MLP_PASS_SCOPED"
    assert mod.verdict_for({**good, "per_var_acc": 0.5}, pos, neg)[0] == \
        "C1_FAMILY_REPRESENTATION_STOP_SCOPED"
    assert mod.verdict_for(good, {"per_var_acc": 0.8}, neg)[0] == \
        "C1_FAMILY_MLP_APPARATUS_FAIL"
    assert mod.verdict_for({**good, "entropy_mean": 0.01}, pos, neg)[0] == \
        "C1_FAMILY_MLP_OTHER_FAIL"


def test_real_data_has_expected_shape_and_five_families():
    _, samples = mod.base.load_samples("c1_curve_q", "6")
    assert len(samples) == 232
    assert len({s["task_key"] for s in samples}) == 116
    assert {s["true"] for s in samples} == set(mod.FAMS)
    assert mod.base.features(samples[0]["curve"]).shape == (40,)
