"""0585 contract test for the P4/P5 boundary-gradient driver.

Frozen by docs/0585_预注册_P4P5邻域破坏梯度_孤立点普适性复现_2026-12-02.md.
Pre-green: this test MUST FAIL (ImportError) until the driver exists.
Post-green: this test MUST PASS with 9/9 checks.
"""
from __future__ import annotations
import json
from fractions import Fraction
from pathlib import Path

from logs.automation.a_0585_p4p5_boundary_driver import (
    O1_ORIG, run, build_p4_arm, build_p5_arm, ARMS,
)

ROOT = Path(__file__).resolve().parents[1]


def test_01_p4_arms_eight():
    """P4 has 8 arms."""
    p4 = {k: v for k, v in ARMS.items() if k.startswith("A4-")}
    assert len(p4) == 8


def test_02_p5_arms_eight():
    """P5 has 8 arms."""
    p5 = {k: v for k, v in ARMS.items() if k.startswith("A5-")}
    assert len(p5) == 8


def test_03_a4_100_anchor_8_of_8():
    """A4-100 (P4 construction-correct) must reproduce 0559/0581 REG-ORIG 8/8."""
    arm = run_arm("A4-100", build_p4_arm(ARMS["A4-100"]))
    assert arm["hit_count"] == 8


def test_04_a5_100_anchor_8_of_8():
    """A5-100 (P5 construction-correct) must reproduce 0559/0581 REG-ORIG 8/8."""
    arm = run_arm("A5-100", build_p5_arm(ARMS["A5-100"]))
    assert arm["hit_count"] == 8


def test_05_a4_200_anchor_6_of_8():
    """A4-200 (P4 B doubling) must reproduce 0581 BRK-P4 6/8."""
    arm = run_arm("A4-200", build_p4_arm(ARMS["A4-200"]))
    assert arm["hit_count"] == 6


def test_06_a5_200_anchor_6_of_8():
    """A5-200 (P5 B doubling) must reproduce 0581 BRK-P5 6/8."""
    arm = run_arm("A5-200", build_p5_arm(ARMS["A5-200"]))
    assert arm["hit_count"] == 6


def test_07_g1_lt_g0_per_arm():
    """Every arm must have G1 < G0_frozen (discrimination invariant)."""
    result = run()
    for cls in ("p4_arms", "p5_arms"):
        for arm_name, arm in result[cls].items():
            assert Fraction(arm["g1_sse"]) < Fraction(arm["g0_frozen_sse"]), arm_name


def test_08_other_six_families_preserved():
    """Other six families (O-P3-24/30, O-P6-6/8, plus the other class) verbatim."""
    result = run()
    # P4 arms must preserve O-P5-80/90 (other class) and O-P3/O-P6
    for arm_name, arm in result["p4_arms"].items():
        for fam_name in ("O-P5-80", "O-P5-90", "O-P3-24", "O-P3-30", "O-P6-6", "O-P6-8"):
            assert Fraction(arm["families"][fam_name]["B"]) == O1_ORIG[fam_name][4], (arm_name, fam_name)
    # P5 arms must preserve O-P4-23/25 (other class) and O-P3/O-P6
    for arm_name, arm in result["p5_arms"].items():
        for fam_name in ("O-P4-23", "O-P4-25", "O-P3-24", "O-P3-30", "O-P6-6", "O-P6-8"):
            assert Fraction(arm["families"][fam_name]["B"]) == O1_ORIG[fam_name][4], (arm_name, fam_name)


def test_09_verdict_is_universal_isolated_or_other():
    """Verdict must be one of the frozen leaves (FAILURE_PRIORITY)."""
    result = run()
    valid = {
        "APPARATUS_FAIL", "APPARATUS_FAIL_NO_DISCRIMINATION",
        "CONSTRUCTION_BOUNDARY_UNIVERSAL_ISOLATED_POINT_SCOPED",
        "CONSTRUCTION_BOUNDARY_UNIVERSAL_GRADUAL_SCOPED",
        "CONSTRUCTION_BOUNDARY_UNIVERSAL_STABLE_SCOPED",
        "CONSTRUCTION_BOUNDARY_UNIVERSAL_NONMONOTONIC_SCOPED",
        "MODIFIER_NONGREEDY_PROBE_FAIL_REGRESSION",
        "UNCLASSIFIED_APPARATUS_FAILURE",
    }
    assert result["verdict"] in valid, result["verdict"]


def run_arm(arm_name, families):
    """Local helper to run a single arm (re-exports run_arm from driver)."""
    from logs.automation.a_0585_p4p5_boundary_driver import run_arm as _ra
    return _ra(arm_name, families)
