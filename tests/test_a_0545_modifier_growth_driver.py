"""0545 modifier-growth contract. RED-BEFORE-GREEN."""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0545_modifier_growth_driver.py"
RUN = ROOT / "results" / "0545_modifier_growth.json"


def test_driver_exists():
    assert DRIVER.exists(), f"driver missing: {DRIVER}"


def test_runs_and_writes():
    r = subprocess.run([sys.executable, str(DRIVER)], capture_output=True, text=True)
    assert r.returncode == 0, f"driver failed: {r.stderr}"
    assert RUN.exists(), "run file missing"


def test_g0_is_leaf3():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["g0_is_leaf3"], "G0 must be leaf=3"


def test_g3_lt_g0():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["g3_sse"] < data["g0_sse"], f"G3({data['g3_sse']}) must be < G0({data['g0_sse']})"


def test_g1_lt_g0():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["g1_sse"] < data["g0_sse"], f"G1({data['g1_sse']}) must be < G0({data['g0_sse']})"


def test_verdict():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["verdict"] == "MODIFIER_GROWTH_PASS_SCOPED", f"verdict={data['verdict']}"


def test_dual_run_consistent():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["byte_identical"], "run1 must equal run2"
