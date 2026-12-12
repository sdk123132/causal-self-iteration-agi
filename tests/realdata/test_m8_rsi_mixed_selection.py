"""0787 混合二次/仿射结构选择的装置与判词契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_rsi_mixed_selection.py"
SPEC = importlib.util.spec_from_file_location("m8_rsi_mixed_selection", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_grid_counts_and_holdout_excluded_from_truth_fit():
    tasks = mod.build_tasks()
    assert len(tasks) == 104
    assert sum(t["kind"] == "quadratic" for t in tasks) == 72
    assert sum(t["kind"] == "affine" for t in tasks) == 32
    assert all(set(t["evidence_y"]) == {str(t["hx"]), str(t["cx"]), "7"} for t in tasks)
    assert any(t["cx"] == 5 for t in tasks)
    assert all(t["b"] == pytest.approx(
        mod.truth(t, t["hx"]) - t["m"] * t["hx"]) for t in tasks)


def test_affine_truth_rejects_quadratic_at_epsilon():
    for a in mod.AFFINE_A:
        spec = {"kind": "affine", "a": a, "c": -1}
        xs = (1, 3, 7)
        ys = tuple(mod.truth(spec, x) for x in xs)
        fit = mod.quality.fit_candidate("quadratic", xs, ys)
        assert fit["max_abs_residual"] > mod.EPS


def test_weak_quadratic_can_be_approximated_by_affine_within_eps():
    spec = {"kind": "quadratic", "a": 0.02, "c": 1, "cx": 3}
    spec["evidence_y"] = {str(x): mod.truth(spec, x) for x in (1, 3, 7)}
    xs = (1, 3, 7)
    ys = tuple(spec["evidence_y"][str(x)] for x in xs)
    assert mod.evaluate_arm("affine", xs, ys, spec)["approx_valid"]
    assert mod.evaluate_arm("quadratic", xs, ys, spec)["approx_valid"]


def test_selection_order_and_abstention():
    def arm(valid):
        return {"approx_valid": valid}
    assert mod.select_structure({"quadratic": arm(True), "affine": arm(True)}) == "quadratic"
    assert mod.select_structure({"quadratic": arm(False), "affine": arm(True)}) == "affine"
    assert mod.select_structure({"quadratic": arm(False), "affine": arm(False)}) is None


def test_delta_requires_old_and_select_valid():
    task = {"arms": {"affine": {"approx_valid": False, "sse": 1.0}},
            "selected": {"sse": 0.0}}
    assert mod.delta_for(task) is None
    task["arms"]["affine"]["approx_valid"] = True
    assert mod.delta_for(task) == pytest.approx(1.0)
    task["selected"] = None
    assert mod.delta_for(task) is None


def test_verdict_tree_branches():
    base = {
        "quadratic_summary": {"common_valid": 60, "outcomes": {"NEW_BETTER": 60, "NEW_WORSE": 0},
                              "delta_sse_mean": 1.0},
        "affine_summary": {"old_valid": 32, "common_valid": 32, "select_valid": 32,
                           "select_affine_among_common": 32, "select_affine_among_valid": 32,
                           "outcomes": {"NEW_WORSE": 0}},
        "overall_old_valid": 90, "overall_select_valid": 92,
        "by_family": {
            "q1": {"kind": "quadratic", "delta_sse_mean": 1.0},
            "q2": {"kind": "quadratic", "delta_sse_mean": 2.0},
            "q3": {"kind": "quadratic", "delta_sse_mean": 0.5},
        },
    }
    assert mod.verdict_for(base) == "MIXED_SELECTION_QUALITY_PASS_SCOPED"
    harm = {**base, "affine_summary": {**base["affine_summary"], "select_affine_among_common": 30}}
    assert mod.verdict_for(harm) == "AFFINE_HARM_OR_SELECTION_FAIL"
    qharm = {**base, "by_family": {**base["by_family"], "q1": {"kind": "quadratic", "delta_sse_mean": -1.0}}}
    assert mod.verdict_for(qharm) == "QUAD_SELECTION_HARM"
    no_gain = {**base, "quadratic_summary": {**base["quadratic_summary"],
               "outcomes": {"NEW_BETTER": 10, "NEW_WORSE": 0}}}
    assert mod.verdict_for(no_gain) == "SELECTION_NO_REGRESSION_BUT_NO_QUAD_QUALITY_GAIN"
    missing = {**base, "affine_summary": {**base["affine_summary"], "old_valid": 0}}
    assert mod.verdict_for(missing) == "MIXED_BOTH_VALID_NOT_IDENTIFIABLE"


def test_one_real_task_exact_path_has_no_fixture_keyerror():
    spec = mod.build_tasks()[0]
    row = mod.run_task(spec, run_exact=True)
    assert set(row["exact"]) == {"affine", "quadratic"}
    for result in row["exact"].values():
        assert result["status"] != "EXCEPTION"
