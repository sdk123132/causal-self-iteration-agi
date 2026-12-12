"""Contract tests for 0574 P3-conflation probe driver.

Frozen by docs/0574_更正预注册_P3被吞并结构分析_判别力先行_v2_2026-12-02.md.
Dual-axis review approved (spec 12/12 + impl 10/10 / 0 blocking).
"""
from __future__ import annotations
import json
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0574_p3_conflate_probe_driver.py"
RESULTS = ROOT / "results" / "0574_p3_conflate_probe.json"


@pytest.fixture(scope="module")
def result():
    if not DRIVER.exists():
        pytest.skip("driver not implemented yet")
    if not RESULTS.exists():
        pytest.skip("result not produced yet")
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def test_driver_file_exists():
    assert DRIVER.exists(), "driver must be implemented"


def test_result_file_exists():
    assert RESULTS.exists(), "result must be produced"


def test_schema_version(result):
    assert result["schema"] == "causal-rsi-0574-p3-conflate-probe-v1"


def test_unit_tag(result):
    assert result["unit"] == "M7-5a.MODIFIER-NONGREEDY-P3-CONFLATE-ANALYSIS"


def test_eight_families(result):
    assert result["n_eval"] == 8


def test_cand_p3_params_frozen(result):
    fams = result["families"]
    # CAND-P3-A: t=200, u=-1400, k=-21600, B=900
    # CAND-P3-B: t=210, u=-1470, k=-22680, B=945
    # u/k/B are stringified (Fraction serialization)
    assert fams["CAND-P3-A"]["t"] == 200
    assert fams["CAND-P3-A"]["u"] == "-1400"
    assert fams["CAND-P3-A"]["k"] == "-21600"
    assert fams["CAND-P3-A"]["B"] == "900"
    assert fams["CAND-P3-B"]["t"] == 210
    assert fams["CAND-P3-B"]["u"] == "-1470"
    assert fams["CAND-P3-B"]["k"] == "-22680"
    assert fams["CAND-P3-B"]["B"] == "945"


def test_o4_six_families_preserved(result):
    fams = result["families"]
    # O4 six families must be preserved verbatim
    assert fams["O4-P4-36"]["t"] == 36
    assert fams["O4-P4-38"]["t"] == 38
    assert fams["O4-P5-160"]["t"] == 160
    assert fams["O4-P5-170"]["t"] == 170
    assert fams["O4-P6-24"]["t"] == 24
    assert fams["O4-P6-26"]["t"] == 26


def test_g0_frozen_leaf_3(result):
    assert result["g0_frozen_leaf"] == 3


def test_feature_diagnosis_present(result):
    assert "feature_diagnosis" in result
    diag = result["feature_diagnosis"]
    assert len(diag) == 50  # 50 features
    for fi in range(50):
        assert "min" in diag[fi]
        assert "max" in diag[fi]
        assert "cand_p3_in_p4_p5_interval" in diag[fi]


def test_byte_identical(result):
    assert result["byte_identical"] is True


def test_verdict_in_tree(result):
    verdict = result["verdict"]
    allowed = {
        "APPARATUS_FAIL",
        "APPARATUS_FAIL_NO_DISCRIMINATION",
        "P3_CONFLATED_ROOT_CAUSE_GEOMETRY_SCOPED",
        "P3_CONFLATED_ROOT_CAUSE_BIAS_SCOPED",
        "P3_CONFLATED_ROOT_CAUSE_MIXED_SCOPED",
        "P3_CONFLATED_ROOT_CAUSE_OTHER_SCOPED",
        "MODIFIER_NONGREEDY_PROBE_FAIL_REGRESSION",
        "UNCLASSIFIED_APPARATUS_FAILURE",
    }
    assert verdict in allowed, f"verdict {verdict} not in frozen tree"
