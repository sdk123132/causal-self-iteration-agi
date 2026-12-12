"""0751 多变量 v2 装置守卫与共享初始数据契约测试。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_c2_multivar_v2 as m


def test_cubic_guard_accepts_six_points_and_rejects_three():
    rng = np.random.default_rng(1)
    r6, c6, ok6 = m.guard_design(rng.uniform(-1, 1, 6))
    r3, c3, ok3 = m.guard_design(rng.uniform(-1, 1, 3))
    assert ok6 and r6 == 4 and np.isfinite(c6)
    assert not ok3 and r3 < 4


def test_initial_data_is_deterministic_and_shared_shape():
    rng = np.random.default_rng(2)
    fams = [m.FAMS[1], m.FAMS[3]]
    fs = [m.base.truth_fn(rng, fams[0]), m.base.truth_fn(rng, fams[1])]
    cs = [-0.2, 0.3]
    init = m.make_initial(rng, fs, cs)
    assert len(init[0][0]) == m.N_INIT and len(init[1][0]) == m.N_INIT
    clone = m.copy_data(init)
    assert clone[0][0] == init[0][0] and clone[1][1] == init[1][1]
    clone[0][0][0] = 9.0
    assert init[0][0][0] != 9.0


def test_shared_initial_is_identical_across_arms_for_same_task():
    rng = np.random.default_rng(3)
    fams = [m.FAMS[1], m.FAMS[2]]
    fs = [m.base.truth_fn(rng, fams[0]), m.base.truth_fn(rng, fams[1])]
    cs = [0.0, 0.1]
    init = m.make_initial(rng, fs, cs)
    a = m.copy_data(init)
    b = m.copy_data(init)
    assert a[0][0] == b[0][0] and a[1][0] == b[1][0]
    assert a[0][1] == b[0][1] and a[1][1] == b[1][1]
