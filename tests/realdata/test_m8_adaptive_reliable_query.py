"""0802 任务相关可靠点装置与配对契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_adaptive_reliable_query.py"
SPEC = importlib.util.spec_from_file_location("m8_adaptive_reliable_query", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_grid_is_96_and_integer_consistent():
    tasks = mod.build_tasks()
    assert len(tasks) == 96
    assert sum(t["kind"] == "quadratic" for t in tasks) == 48
    assert sum(t["kind"] == "affine" for t in tasks) == 48
    assert all(isinstance(t["b"], int) for t in tasks)


def test_all_candidate_pairs_have_nonzero_d_on_legal_points():
    s = mod.base._src()
    for spec in mod.build_tasks():
        pair = mod.pair_for(s, spec)
        points, best_rel, best_oracle = mod.task_structure(spec, pair)
        assert points
        assert best_rel in points and best_oracle in points
        assert all(v["D"] != 0 for v in points.values())


def test_noise_and_posterior_are_deterministic():
    a = mod.noise(802000, "q:1", 7)
    b = mod.noise(802000, "q:1", 7)
    assert a == b
    f = np.array([0.0, 10.0])
    p = mod.posterior(f, 7, 0.1)
    assert p[0] > p[1] and np.isclose(p.sum(), 1)


def test_legal_and_fixed_fallback():
    spec = {"hx": 2, "cx": 3}
    legal = mod.legal(spec)
    assert 2 not in legal and 3 not in legal
    rng = np.random.default_rng(1)
    x = mod.choose("fixed_2", spec, {}, rng)
    assert x in legal


def test_expected_probability_monotone():
    assert mod.expected_correct(10, 7) > mod.expected_correct(1, 7)
    assert 0.5 <= mod.expected_correct(0, 7) <= 1.0
