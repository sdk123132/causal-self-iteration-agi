"""Contract tests for 0557 modifier-no-p6-third-gen driver.

Frozen by docs/0557_预注册_修改器同分布无P6时第三代增量_2026-12-02.md.
Dual-axis review: PREREG_REVIEW_PASS (0/0/20/approved).
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0557_modifier_no_p6_third_gen_driver.py"
RESULT = ROOT / "results" / "0557_modifier_no_p6_third_gen.json"


def test_driver_exists():
    assert DRIVER.exists(), f"driver missing: {DRIVER}"


def test_result_exists():
    assert RESULT.exists(), f"result missing: {RESULT}"


def test_result_schema():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    assert data["schema"] == "causal-rsi-0557-modifier-no-p6-third-gen-v1"
    assert data["unit"] == "M7-5a.MODIFIER-NO-P6-THIRD-GEN-01"
    assert data["doc"] == "0557"


def test_g0_is_leaf3():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    assert data["g0_is_leaf3"] is True


def test_g1_lt_g0():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    from fractions import Fraction
    assert Fraction(data["g1_sse"]) < Fraction(data["g0_sse"]), "G1 must be < G0"


def test_g3_equals_g2_exact():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    from fractions import Fraction
    assert Fraction(data["g3_sse"]) == Fraction(data["g2_sse"]), "G3 must == G2 (exact)"


def test_verdict():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    assert data["verdict"] == "MODIFIER_NO_P6_G3_EQUALS_G2_SCOPED"


def test_byte_identical():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    assert data["byte_identical"] is True


def test_g3_tree_equals_g2_tree():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    assert data["g3_tree_equals_g2_tree"] is True


def test_g1_stump_self_cancelling():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    assert data["g1_stump_self_cancelling"] is True


def test_delta_g3_minus_g2_zero():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    from fractions import Fraction
    assert Fraction(data["delta_g3_minus_g2"]) == 0


def test_training_set_is_t0_only():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    assert data["training_set"] == "T0_only"
    assert data["n_train"] == 6


def test_eval_set_is_h_no_p6():
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    assert data["eval_set"] == "H_NO_P6"
    assert data["n_eval"] == 8
