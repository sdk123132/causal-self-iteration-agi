"""0543 G1 cover-crack contract. RED-BEFORE-GREEN."""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0542_g1_crack_driver.py"
RUN = ROOT / "results" / "0542_g1_crack.json"


def test_driver_exists():
    assert DRIVER.exists(), f"driver missing: {DRIVER}"


def test_runs_and_writes():
    r = subprocess.run([sys.executable, str(DRIVER)], capture_output=True, text=True)
    assert r.returncode == 0, f"driver failed: {r.stderr}"
    assert RUN.exists(), "run file missing"


def test_baseline_root_f0():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["baseline_root_feature"] == 0, f"baseline root={data['baseline_root_feature']}"


def test_crack_root_shifted():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["crack_root_feature"] != 0, f"crack root still {data['crack_root_feature']}"


def test_hp6_correct():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["h_p6_correct"], "G1_crack must fix H-P6 predictions"


def test_hp4_no_regress():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["h_p4_no_regress"], "G1_crack must not regress H-P4"


def test_verdict():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["verdict"] == "G1_COVER_CRACK_PASS_SCOPED", f"verdict={data['verdict']}"
