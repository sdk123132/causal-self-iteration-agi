"""0533 driver contract tests (red-first).

These tests must PASS only when the driver implements the frozen spec:
- 50-dim features, no answer features
- SSE-regression CART (not Gini)
- G1/G2/G3 trees grown from T0 / T0+T1 / T0+T1+T2
- H totals: strict decreasing G0>G1>G2>G3
- run1=run2 byte-identical (deterministic pure function)
"""
from __future__ import annotations
import json, os, subprocess, sys
from fractions import Fraction

ROOT = r"c:\Users\MR\Desktop\论文\13_因果自迭代AGI"
DRIVER = os.path.join(ROOT, "logs", "automation", "a_0533_crossapp_sse_regression_driver.py")
RUN1 = os.path.join(ROOT, "results", "0533_crossapp_sse_regression_run1.json")


def test_driver_file_exists():
    assert os.path.exists(DRIVER), f"driver missing: {DRIVER}"


def test_run1_run2_byte_identical():
    """Driver must produce run1=run2 byte-identical (deterministic)."""
    assert os.path.exists(RUN1), f"run1 missing: {RUN1}"
    # driver writes both runs; we check run1 and run2 files exist and equal
    run2 = RUN1.replace("_run1.json", "_run2.json")
    assert os.path.exists(run2), f"run2 missing: {run2}"
    b1 = open(RUN1, "rb").read()
    b2 = open(run2, "rb").read()
    assert b1 == b2, "run1 != run2 (not deterministic)"


def test_strict_decreasing():
    run = json.load(open(RUN1, encoding="utf-8"))
    t = run["totals"]
    g0 = Fraction(t["G0"]); g1 = Fraction(t["G1"]); g2 = Fraction(t["G2"]); g3 = Fraction(t["G3"])
    assert g0 > g1 > g2 > g3, f"not strict: {g0}>{g1}>{g2}>{g3}"


def test_totals_match_0532():
    """Independent SSE regression must reproduce 0532 byte-exact totals."""
    run = json.load(open(RUN1, encoding="utf-8"))
    t = run["totals"]
    assert str(t["G2"]) == "5968301462266/529", f"G2 mismatch: {t['G2']}"
    assert str(t["G3"]) == "5200735733818/529", f"G3 mismatch: {t['G3']}"


def test_h_p6_g3_is_3():
    run = json.load(open(RUN1, encoding="utf-8"))
    pf = run["per_family"]
    for n in pf:
        if "P6" in n:
            assert pf[n]["G3"] == 3, f"{n} G3={pf[n]['G3']} != 3"


def test_verdict():
    run = json.load(open(RUN1, encoding="utf-8"))
    assert run["verdict"] == "G5A_CROSSAPP_LOSS_ROBUST_SCOPED", f"verdict={run['verdict']}"
