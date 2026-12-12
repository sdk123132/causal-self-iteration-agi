"""Contract tests for 0590 O2 open-family crossgen replication driver.

Red-first: this file imports a_0590_crossgen_o2_driver which does not exist
yet -> ImportError (red). After driver implementation -> all green.
"""
from __future__ import annotations
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "logs" / "automation"))

import a_0590_crossgen_o2_driver as drv  # noqa: E402


def test_o2_family_table_is_0565_spec():
    """FAMILIES must match 0565 §2.1 frozen O2 eight families exactly."""
    assert set(drv.FAMILIES) == {
        "O2-P3-32", "O2-P3-34", "O2-P4-31", "O2-P4-33",
        "O2-P5-100", "O2-P5-110", "O2-P6-10", "O2-P6-12",
    }
    # spot-check P5 rational params (non-integer class)
    assert drv.FAMILIES["O2-P5-100"] == ("P5", 100, Fraction(-400, 23), Fraction(-60000, 23), Fraction(2500, 23), 5)


def test_g0_frozen_baseline_0551():
    """G0_frozen(leaf=3) total SSE must equal 0551 §2.3 O2 baseline."""
    res = drv.run()
    assert Fraction(res["g0_frozen_sse"]) == Fraction(101709675378742, 529)


def test_g1_and_g2_baselines():
    res = drv.run()
    assert Fraction(res["g1_sse"]) == Fraction(7717006836242, 529)
    assert Fraction(res["g2_sse"]) == Fraction(6628600762642, 529)


def test_g3_equals_g2_predicted():
    """H1 fails (F1) -> G3 == G2, the predicted L2 leaf."""
    res = drv.run()
    assert Fraction(res["g3_sse"]) == Fraction(res["g2_sse"])


def test_final_eight_hits():
    res = drv.run()
    assert res["final_hits"] == 8
    for name in drv.FAMILIES:
        label = drv.FAMILIES[name][5]
        assert res["picks"][name] == label, f"{name} pick={res['picks'][name]} label={label}"


def test_g3_tree_equals_g2_tree():
    """F3 secondary trigger: no real third-generation split."""
    res = drv.run()
    assert res["g3_tree"] == res["g2_tree"]


def test_equal_budget_arm():
    res = drv.run()
    # equal_budget_no_update arm (== G0_reopt, no further update) must be >= G2
    assert Fraction(res["equal_budget_sse"]) >= Fraction(res["g2_sse"])


def test_byte_identical_runs():
    """Deterministic pure function: run twice -> byte-identical payload.

    run() returns Fraction objects inside split_history; compare via the same
    Fraction-stringifying default the driver uses for payload serialization.
    """
    def _fracstr(o):
        if isinstance(o, Fraction):
            return str(o)
        raise TypeError(f"not serializable: {type(o)}")
    r1 = drv.run()
    r2 = drv.run()
    p1 = json.dumps(r1, sort_keys=True, default=_fracstr)
    p2 = json.dumps(r2, sort_keys=True, default=_fracstr)
    assert p1 == p2
