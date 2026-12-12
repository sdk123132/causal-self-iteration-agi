"""Contract tests for 0578 P3 construction necessity causal test driver.

Frozen by docs/0578_预注册_P3构造正确性反向破坏实验_O1O2O3普适性因果测试_2026-12-02.md.
Dual-axis review approved (spec 32/32 + impl 10/10 / 0 blocking).
"""
from __future__ import annotations
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0578_p3_construction_necessity_driver.py"
RESULTS = ROOT / "results" / "0578_p3_construction_necessity.json"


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
    assert result["schema"] == "causal-rsi-0578-p3-construction-necessity-v1"


def test_unit_tag(result):
    assert result["unit"] == "M7-5a.MODIFIER-NONGREEDY-P3-CONSTRUCTION-NECESSITY-CAUSAL-TEST"


def test_three_break_groups(result):
    bg = result["break_groups"]
    for g in ("BRK-O1", "BRK-O2", "BRK-O3"):
        assert g in bg, f"{g} missing"


def test_break_p3_params_frozen(result):
    bg = result["break_p3_params"]
    # BRK-O1: P3-24 B=216, P3-30 B=270
    assert bg["BRK-O1-A"]["t"] == 24
    assert bg["BRK-O1-A"]["B"] == "216"
    assert bg["BRK-O1-B"]["t"] == 30
    assert bg["BRK-O1-B"]["B"] == "270"
    # BRK-O2: P3-32 B=288, P3-34 B=306
    assert bg["BRK-O2-A"]["t"] == 32
    assert bg["BRK-O2-A"]["B"] == "288"
    assert bg["BRK-O2-B"]["t"] == 34
    assert bg["BRK-O2-B"]["B"] == "306"
    # BRK-O3: P3-42 B=378, P3-44 B=396
    assert bg["BRK-O3-A"]["t"] == 42
    assert bg["BRK-O3-A"]["B"] == "378"
    assert bg["BRK-O3-B"]["t"] == 44
    assert bg["BRK-O3-B"]["B"] == "396"


def test_a_match_at_r3_present(result):
    for g in ("BRK-O1", "BRK-O2", "BRK-O3"):
        assert "a_match_at_r3" in result["break_groups"][g]


def test_historical_regression_checks_present(result):
    assert "o1_regression_check" in result
    assert "o2_regression_check" in result
    assert "o3_regression_check" in result


def test_byte_identical(result):
    assert result["byte_identical"] is True


def test_verdict_in_tree(result):
    verdict = result["verdict"]
    allowed = {
        "APPARATUS_FAIL",
        "APPARATUS_FAIL_NO_DISCRIMINATION",
        "P3_CONSTRUCTION_NECESSARY_UNIVERSAL_SCOPED",
        "P3_CONSTRUCTION_NOT_NECESSARY_SCOPED",
        "P3_CONSTRUCTION_NECESSARY_PARTIAL_SCOPED",
        "MODIFIER_NONGREEDY_PROBE_FAIL_REGRESSION",
        "UNCLASSIFIED_APPARATUS_FAILURE",
    }
    assert verdict in allowed, f"verdict {verdict} not in frozen tree"
