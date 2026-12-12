"""0539 G5a open-domain three-generation transfer replication driver - contract.

RED-STATE FIRST: this contract must FAIL (driver does not exist yet) before the
driver is implemented. Then GREEN after implementation. Frozen by
docs/0550_预注册_G5a开放域三代迁移_第二独立开放族集复现_2026-12-02.md
and results/0550_preregistration_review.json (0/0/47 approved).
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVER_PATH = ROOT / "logs/automation" / "a_0550_open_three_gen_replicate_driver.py"
RUN1 = ROOT / "results" / "0550_open_three_replicate_run1.json"
RUN2 = ROOT / "results" / "0550_open_three_replicate_run2.json"

O2_NAMES = ("O2-P3-32", "O2-P3-34", "O2-P4-31", "O2-P4-33",
            "O2-P5-100", "O2-P5-110", "O2-P6-10", "O2-P6-12")


def _load_driver():
    import importlib.util
    spec = importlib.util.spec_from_file_location("a_0550_driver", DRIVER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_driver_module_exists():
    assert DRIVER_PATH.exists(), "driver must exist"


def test_run_products_exist_and_byte_identical():
    assert RUN1.exists() and RUN2.exists(), "both run products must exist"
    assert RUN1.read_bytes() == RUN2.read_bytes(), "run1 must be byte-identical to run2"


def test_all_eight_o2_families_present():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    for name in O2_NAMES:
        assert name in data["families"], f"{name} missing"
        assert name in data["arm_scores"]["G0_frozen"]
        assert name in data["arm_scores"]["G1"]
        assert name in data["arm_scores"]["G2"]
        assert name in data["arm_scores"]["G3"]


def test_tree_bound_to_0531():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    assert data["tree_binding"]["bound_to_0531"] is True
    shas = data["tree_binding"]["tree_sha256"]
    assert set(shas.keys()) == {"G1", "G2", "G3"}
    for v in shas.values():
        assert len(v) == 64 and v.isalnum()


def test_chain_g1_gt_g2_gt_g3():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    t = data["totals"]
    g0, g1, g2, g3 = (Fraction(t[a]) for a in ("G0_frozen", "G1", "G2", "G3"))
    assert g1 > g2 > g3, f"chain G1>G2>G3 must hold, got {g1}>{g2}>{g3}"


def test_g0_gt_g1_breaks_on_o2_p6():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    t = data["totals"]
    g0, g1 = Fraction(t["G0_frozen"]), Fraction(t["G1"])
    assert not (g0 > g1), f"G0>G1 must break on O2-P6, got G0={g0} G1={g1}"


def test_g3_dominates_g0():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    t = data["totals"]
    g0, g3 = Fraction(t["G0_frozen"]), Fraction(t["G3"])
    assert g3 < g0, f"G3 must dominate G0, got G3={g3} G0={g0}"


def test_o2_p6_g3_rescues():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    for n in ("O2-P6-10", "O2-P6-12"):
        assert data["arm_scores"]["G1"][n]["point"] == 4, f"{n} G1 must misroute to 4"
        assert data["arm_scores"]["G2"][n]["point"] == 5, f"{n} G2 must be 5"
        assert data["arm_scores"]["G3"][n]["point"] == 3, f"{n} G3 must rescue to 3"


def test_verdict_is_predicted():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    assert data["verdict"] == "G5A_OPEN_THREE_GEN_REPLICATION_SCOPED", \
        f"verdict must equal pre-registered prediction, got {data['verdict']}"
