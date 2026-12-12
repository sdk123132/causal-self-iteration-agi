"""0749 Sachs 两折条件留出协议契约测试（数据缺失时跳过）。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_c2_real_sachs_condhold as m
import m8_c2_real_sachs as base


pytestmark = pytest.mark.skipif(not base.RAW_DIR.exists(), reason="Sachs data cache not present")


def test_fold_partitions_are_disjoint_and_cover_all_conditions():
    for spec in m.FOLDS.values():
        assert set(spec["train"]).isdisjoint(spec["test"])
        assert set(spec["train"]) | set(spec["test"]) == set(base.CONDITIONS)
        assert all(c in spec["train"] for c in m.INITIAL)
        assert len(spec["query"]) == 4


def test_condition_split_never_puts_test_conditions_in_train():
    data, _, _ = base.load_real_data()
    for spec in m.FOLDS.values():
        train_norm, test_norm = m.make_cond_split(m.SEEDS[0], data, spec)
        assert set(train_norm) == set(spec["train"])
        assert set(test_norm) == set(spec["test"])
        assert set(train_norm).isdisjoint(test_norm)


def test_condition_split_is_deterministic_and_bounded():
    data, _, _ = base.load_real_data()
    spec = m.FOLDS["A"]
    a = m.make_cond_split(m.SEEDS[0], data, spec)
    b = m.make_cond_split(m.SEEDS[0], data, spec)
    assert all(np.array_equal(a[0][c], b[0][c]) for c in a[0])
    assert all(np.array_equal(a[1][c], b[1][c]) for c in a[1])
    assert all(len(v) <= m.N_TRAIN_PER_COND for v in a[0].values())
    assert all(len(v) <= m.N_TEST_PER_COND for v in a[1].values())
