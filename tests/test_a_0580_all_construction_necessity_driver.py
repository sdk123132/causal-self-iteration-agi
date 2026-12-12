"""Contract tests for 0580 all-construction-necessity driver.

Frozen by docs/0580_预注册_P4P5P6构造正确性反向破坏_全四类普适性因果测试_2026-12-02.md.
First red (driver not implemented) -> implement driver -> green.
"""
from __future__ import annotations
from fractions import Fraction

import pytest

from logs.automation import a_0580_all_construction_necessity_driver as drv


def test_reg_orig_is_8_of_8():
    res = drv.run()
    assert res["reg_orig_check"]["ok"] is True
    assert res["reg_orig_check"]["observed_hit_count"] == 8


def test_break_p4_signature_broken():
    res = drv.run()
    grp = res["break_groups"]["BRK-P4"]
    # P4 two families must have signature_match == [] at r=4
    for fam in ("BRK-P4-A", "BRK-P4-B"):
        assert grp["families"][fam]["signature_match"] == []


def test_break_p5_signature_broken():
    res = drv.run()
    grp = res["break_groups"]["BRK-P5"]
    for fam in ("BRK-P5-A", "BRK-P5-B"):
        assert grp["families"][fam]["signature_match"] == []


def test_break_p6_signature_broken():
    res = drv.run()
    grp = res["break_groups"]["BRK-P6"]
    for fam in ("BRK-P6-A", "BRK-P6-B"):
        assert grp["families"][fam]["signature_match"] == []


def test_all_groups_g1_lt_g0_frozen():
    res = drv.run()
    for gname in ("BRK-P4", "BRK-P5", "BRK-P6"):
        grp = res["break_groups"][gname]
        assert Fraction(grp["g1_sse"]) < Fraction(grp["g0_frozen_sse"]), gname


def test_break_groups_hit_count_lte_6():
    res = drv.run()
    for gname in ("BRK-P4", "BRK-P5", "BRK-P6"):
        grp = res["break_groups"][gname]
        assert grp["hit_count"] <= 6, f"{gname} hits={grp['hit_count']}"


def test_verdict_in_tree():
    res = drv.run()
    assert res["verdict"] in (
        "ALL_CONSTRUCTION_NECESSARY_UNIVERSAL_SCOPED",
        "CONSTRUCTION_NECESSARY_CLASS_SPECIFIC_SCOPED",
        "CONSTRUCTION_NOT_NECESSARY_OTHER_CLASSES_SCOPED",
        "APPARATUS_FAIL",
        "APPARATUS_FAIL_NO_DISCRIMINATION",
        "MODIFIER_NONGREEDY_PROBE_FAIL_REGRESSION",
        "UNCLASSIFIED_APPARATUS_FAILURE",
    )


def test_other_six_families_signature_intact_in_break_groups():
    """Unbroken families must retain their signature match."""
    res = drv.run()
    # BRK-P4: P3/P5/P6 six families must retain signature
    p4_grp = res["break_groups"]["BRK-P4"]["families"]
    assert p4_grp["O-P3-24"]["signature_match"] == ["a"]
    assert p4_grp["O-P5-80"]["signature_match"] == ["S"]
    assert p4_grp["O-P6-6"]["signature_match"] == ["q"]
    # BRK-P5: P3/P4/P6 six families
    p5_grp = res["break_groups"]["BRK-P5"]["families"]
    assert p5_grp["O-P3-24"]["signature_match"] == ["a"]
    assert p5_grp["O-P4-23"]["signature_match"] == ["a"]
    assert p5_grp["O-P6-6"]["signature_match"] == ["q"]
    # BRK-P6: P3/P4/P5 six families
    p6_grp = res["break_groups"]["BRK-P6"]["families"]
    assert p6_grp["O-P3-24"]["signature_match"] == ["a"]
    assert p6_grp["O-P4-23"]["signature_match"] == ["a"]
    assert p6_grp["O-P5-80"]["signature_match"] == ["S"]


def test_byte_identical_runs():
    import hashlib
    from pathlib import Path
    root = Path(drv.ROOT)
    r1 = (root / "results" / "0580_all_construction_necessity_run1.json").read_bytes()
    r2 = (root / "results" / "0580_all_construction_necessity_run2.json").read_bytes()
    assert hashlib.sha256(r1).hexdigest() == hashlib.sha256(r2).hexdigest()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
