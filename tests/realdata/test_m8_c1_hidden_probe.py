"""0831 隐状态探针最小契约测试。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
sys.path.insert(0, str(ROOT / "src"))
import m8_c1_hidden_probe as h
import m8_c2_multivar_neural_gate as gate
from causal_rsi.drive.causal_internalize import CausalInternalizationModel


def test_hidden_bundle_shape_192_and_aux_shapes():
    model = CausalInternalizationModel(hidden_dim=48, seed=0, prediction_mode="local_cubic")
    rec = gate.VariableRecords()
    for x in (-0.8, -0.2, 0.3, 0.7):
        rec.add_observation(x, float(x))
    for x in (-0.9, 0.9):
        rec.add_intervention(x, float(x))
    f = h.hidden_features(model, rec)
    assert f["hidden_bundle"].shape == (192,)
    assert f["pooled"].shape == (48,)
    assert f["a_hidden"].shape == (48,)
    assert f["e_summary"].shape == (96,)
    assert all(np.all(np.isfinite(v)) for v in f.values())


def test_zero_control_is_deterministic():
    # 零向量输入应保持概率归一；不调用真实任务生成。
    rng = np.random.default_rng(1)
    X = rng.normal(size=(8, 4))
    labels = ["constant", "linear"] * 4
    import m8_c2_curve_parzen_probe as d
    m = d.parzen_fit(X, labels)
    p = d.parzen_predict(m, np.zeros((2, 4)))
    assert np.allclose(p.sum(axis=1), 1.0)


def test_weights_hash_constant_frozen():
    assert h.EXPECTED_WEIGHTS_SHA == gate.FROZEN_WEIGHTS_SHA256
    assert h.SEEDS == gate.GATE_SEEDS
