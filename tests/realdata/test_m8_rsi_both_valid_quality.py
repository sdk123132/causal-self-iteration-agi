"""0781 近似门 both-valid 质量差契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_rsi_both_valid_quality.py"
SPEC = importlib.util.spec_from_file_location("m8_rsi_both_valid_quality", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_approx_gate_uses_three_visible_points_not_holdout():
    xs = (1, 3, 7)
    y = (3.0, 19.0, 99.0)  # exact 2x^2+1
    fit = mod.fit_candidate("quadratic", xs, y)
    assert fit["max_abs_residual"] < 1e-12
    assert fit["coefficients"][0] == pytest.approx(2.0)


def test_approx_gate_tolerance_and_c1_coverage():
    # affine y=8x-5 misses the third quadratic point by 40, so rejected at eps=.15.
    assert not mod.approx_valid("affine", (1, 3, 7), (3.0, 19.0, 99.0), 0.15,
                                c1_x=3, c1_y=19.0)
    # Noisy near-affine data can be accepted only within declared tolerance.
    assert mod.approx_valid("affine", (1, 3, 7), (3.02, 18.98, 51.04), 0.15,
                            c1_x=3, c1_y=18.98)


def test_holdout_never_enters_fit():
    spec = {"kind": "quadratic", "a": 0.02, "c": 1, "hx": 1, "cx": 3, "m": 1}
    assert mod.truth(spec, 7) == pytest.approx(1.98)
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        mod.fit_candidate("affine", (1, 3), (mod.truth(spec, 1),))
