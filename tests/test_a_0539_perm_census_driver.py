"""0540 feature-permutation census contract. RED-BEFORE-GREEN."""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0539_perm_census_driver.py"
RUN = ROOT / "results" / "0539_perm_census.json"


def test_driver_exists():
    assert DRIVER.exists(), f"driver missing: {DRIVER}"


def test_runs_and_writes():
    r = subprocess.run([sys.executable, str(DRIVER)], capture_output=True, text=True)
    assert r.returncode == 0, f"driver failed: {r.stderr}"
    assert RUN.exists(), "run file missing"


def test_120_permutations():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["n_total"] == 120, f"want 120, got {data['n_total']}"


def test_60_pass():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["n_pass"] == 60, f"want 60 pass, got {data['n_pass']}"


def test_orig_passes():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["orig_passes"], "ORIG permutation must pass"


def test_verdict():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["verdict"] == "G5A_FEAT_PERM_REGION_SCOPED", f"verdict={data['verdict']}"


def test_pass_condition():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["pass_condition_verified"], "pass condition must be verified"
