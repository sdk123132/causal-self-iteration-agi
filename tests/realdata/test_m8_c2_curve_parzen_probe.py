"""0761 Parzen 探针的最小契约测试。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_c2_curve_probe as base
import m8_c2_curve_parzen_probe as p


def test_feature_dim_40_and_affine_shape_invariance():
    rng = np.random.default_rng(4)
    y = np.sin(np.linspace(-1, 1, 25)) + 0.1 * np.linspace(-1, 1, 25)
    f1 = base.features(y)
    f2 = base.features(3.0 * y + 7.0)
    assert f1.shape == (40,)
    # flat flag不变；log_range随尺度变化；其余形状特征应仿射不变。
    assert f1[0] == f2[0]
    assert not np.isclose(f1[1], f2[1])
    assert np.allclose(f1[2:], f2[2:], atol=1e-10)


def test_flat_curve_flagged():
    f = base.features([2.0] * 25)
    assert f.shape == (40,)
    assert f[0] == 1.0
    assert np.allclose(f[2:27], 0.0)


def test_parzen_separates_simple_classes_and_probabilities_sum_to_one():
    rng = np.random.default_rng(5)
    X = np.vstack([rng.normal(0, 0.1, (10, 2)), rng.normal(2, 0.1, (10, 2))])
    y = ["constant"] * 10 + ["linear"] * 10
    model = p.parzen_fit(X, y)
    prob = p.parzen_predict(model, np.array([[0.0, 0.0], [2.0, 2.0]]))
    assert np.allclose(prob.sum(axis=1), 1.0)
    assert int(np.argmax(prob[0])) == 0
    assert int(np.argmax(prob[1])) == 1
