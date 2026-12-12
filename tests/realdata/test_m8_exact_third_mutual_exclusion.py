"""0800 精确第三点互斥命题契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_exact_third_mutual_exclusion.py"
SPEC = importlib.util.spec_from_file_location("m8_exact_third_mutual_exclusion", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_factor_identity_sanity():
    out = mod.rational_factor_sanity()
    assert out["checked_points"] > 0
    assert "a_q" in out["identity"]


def test_one_real_task_two_worlds():
    spec = mod.base.build_tasks()[0]
    row = mod.run_task(spec)
    assert row["fit_points_equal"]
    assert all(q["nonzero"] for q in row["query_checks"])
    for world in ("quadratic", "affine"):
        w = row["worlds"][world]
        assert w["correct_explains_c2"]
        assert w["wrong_rejected_for_c2"]
        assert w["third_y"] != w["wrong_candidate_y"]


def test_summary_verdict_requires_all_208_worlds():
    summary = {
        "query_points_exact_nonzero": 780,
        "correct_explains_c2": 208,
        "wrong_rejected_for_c2": 208,
        "both_explanatory_pass": 0,
    }
    assert mod.verdict_for(summary) == \
        "EXACT_THIRD_POINT_MUTUAL_EXCLUSION_CONFIRMED_SCOPED"
    # 正确候选因 float ulp 被拒是单独的覆盖指标，不推翻互斥。
    summary["correct_explains_c2"] = 204
    assert mod.verdict_for(summary) == \
        "EXACT_THIRD_POINT_MUTUAL_EXCLUSION_CONFIRMED_SCOPED"
    summary["wrong_rejected_for_c2"] = 207
    assert mod.verdict_for(summary) == \
        "EXACT_THIRD_POINT_THEOREM_BUT_PRODUCTION_DIVERGES"
