"""0804 原始轨迹重建、特征和判词契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_raw_trajectory_family.py"
SPEC = importlib.util.spec_from_file_location("m8_raw_trajectory_family", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_reconstruction_matches_saved_families_and_count():
    samples = mod.reconstruct_samples()
    assert len(samples) == 232
    assert len({s["task_key"] for s in samples}) == 116
    # 6 次 fixed 查询由两个变量共享，每变量干预数为 2..8。
    assert all(2 <= len(s["state"].intervention_x) <= 8 for s in samples)
    for key in {s["task_key"] for s in samples}:
        rows = [s for s in samples if s["task_key"] == key]
        assert sum(len(s["state"].intervention_x) - 2 for s in rows) == 6


def test_feature_dimension_and_finite():
    samples = mod.reconstruct_samples()
    for s in samples[:12]:
        x = mod.features(s["state"])
        assert x.shape == (50,)
        assert np.all(np.isfinite(x))
        n_int = len(s["state"].intervention_x)
        assert x[32:40].sum() == n_int  # mask after 8 obs + 24 intervention entries


def test_parzen_probabilities_and_metrics():
    samples = mod.reconstruct_samples()[:40]
    x = np.array([mod.features(s["state"]) for s in samples])
    y = np.array([mod.FAMS.index(s["true"]) for s in samples])
    p = mod.parzen_fit_predict(x, y, x[:5])
    assert p.shape == (5, 5)
    assert np.allclose(p.sum(axis=1), 1)


def test_truth_positive_control_runs():
    tasks = mod.saved_tasks()
    samples = [{"seed": str(t["seed"]), "task_key": f"{t['seed']}:{t['task_index']}",
                "true": n["true"], "curve": n["truth_curve_q"]}
               for t in tasks for n in t["6"]["neural"]]
    m = mod.evaluate_truth_curve(samples)
    assert m["n"] == 232
    assert m["per_var_acc"] > 0.90
