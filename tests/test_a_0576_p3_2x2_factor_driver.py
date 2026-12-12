"""Contract tests for 0576 P3 2x2 factor driver.

Frozen by docs/0576_预注册_P3可识别性2x2因子分解_构造修正vs t值外移_2026-12-02.md.
Dual-axis review approved (spec 24/24 + impl 10/10 / 0 blocking).
"""
from __future__ import annotations
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0576_p3_2x2_factor_driver.py"
RESULTS = ROOT / "results" / "0576_p3_2x2_factor.json"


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
    assert result["schema"] == "causal-rsi-0576-p3-2x2-factor-v1"


def test_unit_tag(result):
    assert result["unit"] == "M7-5a.MODIFIER-NONGREEDY-P3-2X2-FACTORED-CAUSAL-ANALYSIS"


def test_four_grids(result):
    grids = result["grids"]
    for g in ("GRID-0", "GRID-1", "GRID-2", "GRID-3"):
        assert g in grids, f"{g} missing"


def test_grid_p3_params_frozen(result):
    fams = result["grid_p3_params"]
    # GRID-0: t=20/22, B=9t=180/198
    assert fams["GRID-0-A"]["t"] == 20
    assert fams["GRID-0-A"]["B"] == "180"
    assert fams["GRID-0-B"]["t"] == 22
    assert fams["GRID-0-B"]["B"] == "198"
    # GRID-1: t=20/22, B=9t/2=90/99
    assert fams["GRID-1-A"]["t"] == 20
    assert fams["GRID-1-A"]["B"] == "90"
    assert fams["GRID-1-B"]["t"] == 22
    assert fams["GRID-1-B"]["B"] == "99"
    # GRID-2: t=200/210, B=9t=1800/1890
    assert fams["GRID-2-A"]["t"] == 200
    assert fams["GRID-2-A"]["B"] == "1800"
    assert fams["GRID-2-B"]["t"] == 210
    assert fams["GRID-2-B"]["B"] == "1890"
    # GRID-3: t=200/210, B=9t/2=900/945
    assert fams["GRID-3-A"]["t"] == 200
    assert fams["GRID-3-A"]["B"] == "900"
    assert fams["GRID-3-B"]["t"] == 210
    assert fams["GRID-3-B"]["B"] == "945"


def test_o4_six_families_preserved(result):
    fams = result["o4_six_families"]
    assert fams["O4-P4-36"]["t"] == 36
    assert fams["O4-P4-38"]["t"] == 38
    assert fams["O4-P5-160"]["t"] == 160
    assert fams["O4-P5-170"]["t"] == 170
    assert fams["O4-P6-24"]["t"] == 24
    assert fams["O4-P6-26"]["t"] == 26


def test_a_match_at_r3_present(result):
    for g in ("GRID-0", "GRID-1", "GRID-2", "GRID-3"):
        grids = result["grids"]
        assert "a_match_at_r3" in grids[g], f"{g} missing a_match_at_r3"


def test_grid0_regression_check_present(result):
    assert "grid_0_regression_check" in result
    assert "grid_3_regression_check" in result


def test_byte_identical(result):
    assert result["byte_identical"] is True


def test_verdict_in_tree(result):
    verdict = result["verdict"]
    allowed = {
        "APPARATUS_FAIL",
        "APPARATUS_FAIL_NO_DISCRIMINATION",
        "P3_IDENTIFIABLE_CONSTRUCTION_FACTOR_ONLY_SCOPED",
        "P3_IDENTIFIABLE_GEOMETRY_FACTOR_ONLY_SCOPED",
        "P3_IDENTIFIABLE_JOINT_REQUIRED_SCOPED",
        "P3_IDENTIFIABLE_MIXED_FACTOR_SCOPED",
        "MODIFIER_NONGREEDY_PROBE_FAIL_REGRESSION",
        "UNCLASSIFIED_APPARATUS_FAILURE",
    }
    assert verdict in allowed, f"verdict {verdict} not in frozen tree"
