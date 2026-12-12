"""0537 open-domain three-generation transfer contract. RED-BEFORE-GREEN.

Frozen by docs/0537_预注册_G5a三代复合开放域迁移_P6承重_2026-12-02.md.
0537 dual-axis review approved (0/0/38).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0537_open_three_gen_driver.py"
RUN1 = ROOT / "results" / "0537_open_three_gen_run1.json"
RUN2 = ROOT / "results" / "0537_open_three_gen_run2.json"


def test_driver_exists():
    assert DRIVER.exists(), f"driver missing: {DRIVER}"


def test_runs_and_writes_both_runs():
    r = subprocess.run([sys.executable, str(DRIVER)], capture_output=True, text=True)
    assert r.returncode == 0, f"driver failed: {r.stderr}"
    assert RUN1.exists() and RUN2.exists(), "run files missing"


def test_run1_run2_byte_identical():
    assert RUN1.read_bytes() == RUN2.read_bytes(), "run1 != run2"


def test_verdict_predicted():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    assert data["verdict"] == "G5A_OPEN_THREE_GEN_P6_BEARING_SCOPED", \
        f"verdict={data['verdict']}"


def test_checks_flags():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    c = data["checks"]
    assert c["g1_gt_g2_g3_chain"], f"chain G1>G2>G3: {c['g1_gt_g2_g3_chain']}"
    assert not c["g0_gt_g1"], f"G0>G1 should fail on P6: {c['g0_gt_g1']}"
    assert c["p6_g3_rescues"], "P6 G3 must rescue 5->3"


def test_open_families_disjoint():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    fams = data["families"]
    assert len(fams) == 8, f"want 8 open families, got {len(fams)}"
    t0 = {12,14,16,17,19,21}
    t1 = {55,65,75}
    t2 = {1,2,3}
    h = {26,28,27,29,85,95,4,5}
    for name, f in fams.items():
        t = f["t"]
        assert t not in t0 | t1 | t2 | h, f"{name} t={t} overlaps train"


def test_trees_bound_to_0531():
    data = json.loads(RUN1.read_text(encoding="utf-8"))
    assert data["tree_binding"]["bound_to_0531"], "trees must be byte-bound to 0531 run1"
