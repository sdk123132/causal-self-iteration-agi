"""Contract tests for 0587 cross-generation non-greedy modifier driver.

RED state: driver does not exist yet -> ImportError.
After driver implementation, these must pass.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
from fractions import Fraction

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DRIVER = os.path.join(ROOT, "logs", "automation", "a_0587_crossgen_nongreedy_driver.py")
RUN1 = os.path.join(ROOT, "results", "0587_crossgen_nongreedy_run1.json")
RUN2 = os.path.join(ROOT, "results", "0587_crossgen_nongreedy_run2.json")


def test_driver_exists():
    assert os.path.exists(DRIVER), f"driver missing: {DRIVER}"


def test_run1_run2_byte_identical():
    assert os.path.exists(RUN1), f"run1 missing: {RUN1}"
    assert os.path.exists(RUN2), f"run2 missing: {RUN2}"
    b1 = open(RUN1, "rb").read()
    b2 = open(RUN2, "rb").read()
    assert b1 == b2, "run1 != run2 bytes"


def test_g0_g1_g2_baselines_match_0560():
    data = json.load(open(RUN1, encoding="utf-8"))
    assert Fraction(data["g0_frozen_sse"]) == Fraction(66035525070982, 529), "G0_frozen"
    assert Fraction(data["g0_reopt_sse"]) == Fraction(6780628874706, 529), "G0_reopt"
    assert Fraction(data["g1_sse"]) == Fraction(4366127158482, 529), "G1"
    assert Fraction(data["g2_sse"]) == Fraction(3753434178514, 529), "G2"


def test_g3_equals_g2_prediction_l2():
    data = json.load(open(RUN1, encoding="utf-8"))
    g3 = Fraction(data["g3_sse"])
    g2 = Fraction(data["g2_sse"])
    assert g3 == g2, f"G3={g3} != G2={g2}; prediction L2 (G3==G2) should hold"


def test_final_8_of_8_hits():
    data = json.load(open(RUN1, encoding="utf-8"))
    hits = data["final_hits"]
    assert hits == 8, f"final hits={hits}/8"


def test_g3_tree_equals_g2_tree():
    data = json.load(open(RUN1, encoding="utf-8"))
    assert data["g3_tree"] == data["g2_tree"], "G3 tree should equal G2 tree (no third split)"


def test_equal_budget_arm_not_cheaper():
    data = json.load(open(RUN1, encoding="utf-8"))
    eb = Fraction(data["equal_budget_sse"])
    g3 = Fraction(data["g3_sse"])
    assert eb >= g3, f"equal_budget={eb} < G3={g3}; budget confound"


def test_budget_counters_zero_extra():
    data = json.load(open(RUN1, encoding="utf-8"))
    assert data["env_calls"] <= 104, f"env_calls={data['env_calls']} > 104"
    assert data["modify_calls"] <= 48, f"modify_calls={data['modify_calls']} > 48"
