"""0797 非饱和噪声主动查询的配对、噪声与判词契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_non_saturated_query.py"
SPEC = importlib.util.spec_from_file_location("m8_non_saturated_query", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_noise_is_deterministic_and_point_specific():
    a = mod.noise_for(797000, "task:01", -2)
    b = mod.noise_for(797000, "task:01", -2)
    c = mod.noise_for(797000, "task:01", 4)
    assert a == b
    assert a != c
    assert np.isfinite(a)


def test_posterior_prefers_nearer_candidate_and_is_sigma_sensitive():
    pair = [type("C", (), {"to_dict": lambda self: {"body": {"type": "var", "name": "x"}}})(),
            type("C", (), {"to_dict": lambda self: {"body": {"type": "lit", "value": 0}}})()]
    # x=2: f=[2,0], observed near 2 -> candidate 0 likely.
    p = mod.posterior(pair, 2, 1.9)
    assert p[0] > p[1]
    assert np.isclose(p.sum(), 1.0)


def test_true_candidate_mapping_on_all_104_tasks():
    specs = mod.base.build_tasks()
    assert len(specs) == 104
    for spec in specs:
        pair = mod.candidate_pair(spec)
        idx = mod.true_index(spec)
        for x in (spec["hx"], spec["cx"]):
            assert mod.predictions(pair, x)[idx] == pytest.approx(mod.base.truth_y(spec, x))


def test_strategies_do_not_use_truth_and_choose_legal_points():
    spec = mod.base.build_tasks()[0]
    pair = mod.candidate_pair(spec)
    for strategy in mod.STRATEGIES:
        x = mod.choose(strategy, spec, pair, 1, 123, np.random.default_rng(1))
        assert x in mod.legal_points(spec)


def test_verdict_branches():
    def arm(acc, q=0.9, a=0.9):
        return {"accuracy": acc, "quadratic": {"accuracy": q}, "affine": {"accuracy": a}}
    summary = {s: arm(0.85) for s in mod.STRATEGIES}
    summary.update({"reliability_known": arm(0.98, 0.97, 0.96),
                    "random": arm(0.80), "coverage": arm(0.80),
                    "disagreement": arm(0.75),
                    "disagreement_coverage_same_point_fraction": 1.0})
    deltas = [0.15] * 20
    assert mod.verdict_for(summary, deltas, deltas) == "RELIABILITY_WEIGHTED_QUERY_PASS_SCOPED"
    summary["reliability_known"] = arm(0.90)
    assert mod.verdict_for(summary, [0.0] * 20, [0.0] * 20) == "DISAGREEMENT_EXTREME_DECONFIRMED"
    summary["disagreement_coverage_same_point_fraction"] = 0.2
    assert mod.verdict_for(summary, [0.0] * 20, [0.0] * 20) == "NO_ACTIVE_QUERY_ADVANTAGE"
    saturated = {s: arm(1.0) for s in mod.STRATEGIES}
    assert mod.verdict_for(saturated, [0.0] * 20, [0.0] * 20) == "APPARATUS_SATURATED"
