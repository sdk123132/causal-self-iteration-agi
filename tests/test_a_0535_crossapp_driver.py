"""0535 driver contract tests (red-first).

Freezes the spec from docs/0535 (feature-axis cross-apparatus robustness):
- Two arms on the SAME frozen family table (0531, zero new families):
    * arm ORIG  : 0531 feature construction (50-dim, combined-scale) — baseline control
    * arm BING  : independent construction KEEPING residual block + combined-scale,
                  but block order / difference sets independently rewritten
- Tree loss: SSE-regression CART depth<=3 (same as 0534; NOT re-varying loss).
- G1/G2/G3 grown from T0 / T0+T1 / T0+T1+T2.
- Prediction (preregistered): G5A_FEATURE_AXIS_SENSITIVE_SCOPED
    * ORIG arm: strict G0>G1>G2>G3 with G3 byte-reproducing 0534 (= 5200735733818/529)
    * BING arm: G0>G1>G2 two-generation strict holds, but score(G3)==score(G2)
      (third-generation increment vanishes)
- run1 = run2 byte-identical (deterministic pure function).
"""
from __future__ import annotations
import json, os
from fractions import Fraction

ROOT = r"c:\Users\MR\Desktop\论文\13_因果自迭代AGI"
DRIVER = os.path.join(ROOT, "logs", "automation", "a_0535_crossapp_feature_driver.py")
RUN1 = os.path.join(ROOT, "results", "0535_crossapp_feature_run1.json")
RUN2 = os.path.join(ROOT, "results", "0535_crossapp_feature_run2.json")


def test_driver_file_exists():
    assert os.path.exists(DRIVER), f"driver missing: {DRIVER}"


def test_run1_run2_byte_identical():
    assert os.path.exists(RUN1), f"run1 missing: {RUN1}"
    assert os.path.exists(RUN2), f"run2 missing: {RUN2}"
    b1 = open(RUN1, "rb").read()
    b2 = open(RUN2, "rb").read()
    assert b1 == b2, "run1 != run2 (not deterministic)"


def test_orig_arm_reproduces_0534():
    """Baseline control arm ORIG must byte-reproduce 0534 SSE-regression totals."""
    run = json.load(open(RUN1, encoding="utf-8"))
    o = run["arms"]["ORIG"]["totals"]
    assert str(o["G3"]) == "5200735733818/529", f"ORIG G3 mismatch: {o['G3']}"
    assert str(o["G2"]) == "5968301462266/529", f"ORIG G2 mismatch: {o['G2']}"
    g0 = Fraction(o["G0"]); g1 = Fraction(o["G1"]); g2 = Fraction(o["G2"]); g3 = Fraction(o["G3"])
    assert g0 > g1 > g2 > g3, f"ORIG arm not strict: {g0}>{g1}>{g2}>{g3}"


def test_bing_arm_two_generation_strict():
    """BING arm must still hold G0>G1>G2 (else it is APPARATUS_FAIL_NO_TWO_GENERATION)."""
    run = json.load(open(RUN1, encoding="utf-8"))
    b = run["arms"]["BING"]["totals"]
    g0 = Fraction(b["G0"]); g1 = Fraction(b["G1"]); g2 = Fraction(b["G2"])
    assert g0 > g1 > g2, f"BING arm not two-generation strict: {g0}>{g1}>{g2}"


def test_bing_third_generation_increment_vanishes():
    """Prediction: BING arm score(G3) == score(G2) (third-gen increment gone)."""
    run = json.load(open(RUN1, encoding="utf-8"))
    b = run["arms"]["BING"]["totals"]
    g2 = Fraction(b["G2"]); g3 = Fraction(b["G3"])
    assert g3 == g2, f"BING arm third-gen increment NOT vanished: G2={g2} G3={g3}"


def test_bing_features_keep_residual_and_combined_scale():
    """BING construction must keep combined-scale + candidate residual block (else non-BING)."""
    run = json.load(open(RUN1, encoding="utf-8"))
    assert run["arms"]["BING"]["construction"]["combined_scale"] is True
    assert run["arms"]["BING"]["construction"]["candidate_residual_block"] is True
    assert run["arms"]["BING"]["construction"]["feature_dim"] == 50


def test_verdict():
    run = json.load(open(RUN1, encoding="utf-8"))
    assert run["verdict"] == "G5A_FEATURE_AXIS_SENSITIVE_SCOPED", f"verdict={run['verdict']}"
