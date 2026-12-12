"""0747 Sachs 真实数据适配与 C2 探针的最小契约测试（离线、数据缺失时跳过）。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_c2_real_sachs as m


pytestmark = pytest.mark.skipif(not m.RAW_DIR.exists(), reason="Sachs data cache not present")


def test_real_data_is_9_conditions_7466_cells_and_20_gt_edges():
    data, edges, proteins = m.load_real_data()
    assert len(data) == 9
    assert sum(len(v) for v in data.values()) == 7466
    assert len(edges) == 20
    assert len(proteins) == 11
    assert all(v.shape[1] == 11 for v in data.values())


def test_split_is_seed_deterministic_and_bounded():
    data, _, _ = m.load_real_data()
    a = m.make_split(83001, data)
    b = m.make_split(83001, data)
    assert all(np.array_equal(a[0][c], b[0][c]) for c in m.CONDITIONS)
    assert all(np.array_equal(a[1][c], b[1][c]) for c in m.CONDITIONS)
    assert all(len(a[0][c]) <= m.N_TRAIN_PER_COND for c in m.CONDITIONS)
    assert all(len(a[1][c]) <= m.N_TEST_PER_COND for c in m.CONDITIONS)


def test_pair_fit_detects_cubic_edge_and_rejects_independent_noise():
    rng = np.random.default_rng(7)
    x = rng.uniform(-1, 1, 800)
    edge = m.fit_pair(x, 0.8 * x ** 3 + rng.normal(0, 0.03, len(x)))
    null = m.fit_pair(x, rng.normal(0, 0.3, len(x)))
    assert edge["p_edge"] > 0.5
    assert null["p_edge"] < 0.5


def test_auroc_and_auprc_perfect_ranking():
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    assert m.auroc(scores, labels) == 1.0
    assert m.auprc(scores, labels) == 1.0
