"""0765 噪声信息消融契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_noise_info_ablation.py"
SPEC = importlib.util.spec_from_file_location("m8_noise_info_ablation", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_unknown_profile_cannot_see_center():
    # Same visible records must produce same estimate regardless of hidden center.
    x = np.linspace(-0.8, 0.8, 6)
    y = 2.0 * x + 0.1
    a = mod.estimate_profile(x, y, hidden_center=0.4)
    b = mod.estimate_profile(x, y, hidden_center=-0.4)
    assert a == b


def test_known_and_unknown_sigma_differ_only_when_expected():
    x = np.array([0.0, 0.1, 0.2])
    known = mod.profile_sigma(x, center=0.0, source="known")
    unknown = mod.profile_sigma(x, center=None, source="global", global_sigma=0.2)
    assert known[0] == 0.5
    assert np.all(unknown == 0.2)


def test_shared_noise_same_across_versions_and_arms():
    a = mod.noise_for(89001, 2, 1, 0.45)
    b = mod.noise_for(89001, 2, 1, 0.45)
    assert a == b
    assert a != mod.noise_for(89001, 2, 1, -0.45)


def test_estimated_profile_fallback_is_explicit():
    # Too few points in low/high regions triggers fallback rather than hidden c.
    x = np.array([0.0, 0.01, 0.02])
    y = np.array([0.0, 0.1, 0.2])
    estimate = mod.estimate_profile(x, y, hidden_center=None)
    assert estimate["fallback"] is True
    assert estimate["source"] == "visible_residual_global"


def test_stage_verdict_priority():
    assert mod.judge({"apparatus_ok": False})[0] == "NOISE_INFO_APPARATUS_FAIL"
