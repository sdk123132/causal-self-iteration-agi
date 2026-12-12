"""0565 contract tests: non-greedy SSE-optimal modifier on O2 open 8 families.

Frozen by docs/0565_预注册_非贪心修改器O2开放族集复现_2026-12-02.md.
These tests import the driver module and verify apparatus discrimination,
baseline consistency with 0551 §2.3, and hit rate.
"""
from __future__ import annotations
from fractions import Fraction

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0565_modifier_nongreedy_o2_driver.py"

spec = importlib.util.spec_from_file_location("a_0565_driver", DRIVER)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_g0_frozen_matches_0551_baseline():
    """G0_frozen(leaf=3) SSE must equal 0551 §2.3 O2 G0_frozen."""
    result = mod.run()
    g0_frozen = Fraction(result["g0_frozen_sse"])
    assert g0_frozen == mod.BASELINE_O2_G0_FROZEN, (
        f"G0_frozen {g0_frozen} != 0551 baseline {mod.BASELINE_O2_G0_FROZEN}"
    )


def test_g0_reopt_leaf_is_5():
    """SSE-optimal root leaf label on O2 must be 5 (same as O1)."""
    result = mod.run()
    assert result["g0_reoptimized_leaf"] == 5


def test_g1_lt_g0_frozen():
    """First generation must improve over G0_frozen."""
    result = mod.run()
    g0_frozen = Fraction(result["g0_frozen_sse"])
    g1_sse = Fraction(result["generations"][1]["sse"])
    assert g1_sse < g0_frozen, f"G1 {g1_sse} >= G0_frozen {g0_frozen}"


def test_final_sse_matches_0551_g3():
    """Final total SSE must equal 0551 §2.3 O2 G3 (non-greedy 2-gen convergence)."""
    result = mod.run()
    final = Fraction(result["final_sse"])
    assert final == mod.BASELINE_O2_G3, (
        f"final {final} != 0551 O2 G3 baseline {mod.BASELINE_O2_G3}"
    )


def test_hit_count_8_of_8():
    """Final generation must hit all 8 O2 families."""
    result = mod.run()
    assert result["hit_count"] == 8, f"hit_count={result['hit_count']}/8"


def test_picks_correct_per_class():
    """P3=3, P4=4, P5=5, P6=3 all correct."""
    result = mod.run()
    picks = result["picks"]
    assert picks["O2-P3-32"] == 3 and picks["O2-P3-34"] == 3
    assert picks["O2-P4-31"] == 4 and picks["O2-P4-33"] == 4
    assert picks["O2-P5-100"] == 5 and picks["O2-P5-110"] == 5
    assert picks["O2-P6-10"] == 3 and picks["O2-P6-12"] == 3


def test_split_history_on_d1_or_d2():
    """Split features must be on D1/D2 block (idx 0..7)."""
    result = mod.run()
    for sp in result["split_history"]:
        assert 0 <= sp["fi"] <= 7, f"split feature {sp['fi']} not in D1/D2 block"


def test_verdict_predicted():
    """Verdict must be the predicted leaf."""
    result = mod.run()
    assert result["verdict"] == "MODIFIER_NONGREEDY_O2_GAIN_FULL_SCOPED", (
        f"verdict={result['verdict']}"
    )


def test_byte_identical_double_run():
    """run1==run2 byte-identical (deterministic pure function)."""
    import json
    r1 = json.loads((mod.OUT_RUN1).read_text(encoding="utf-8"))
    r2 = json.loads((mod.OUT_RUN2).read_text(encoding="utf-8"))
    # Re-run twice and compare
    a = mod.run()
    b = mod.run()
    assert a == b, "run() not deterministic"
    # byte_identical flag recorded in OUT
    out = json.loads(mod.OUT.read_text(encoding="utf-8"))
    assert out.get("byte_identical") is True
