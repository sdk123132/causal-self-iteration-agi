"""0547 growth-curve contract. RED-BEFORE-GREEN."""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0547_growth_curve_driver.py"
RUN = ROOT / "results" / "0547_growth_curve.json"


def test_driver_exists():
    assert DRIVER.exists(), f"driver missing: {DRIVER}"


def test_runs_and_writes():
    r = subprocess.run([sys.executable, str(DRIVER)], capture_output=True, text=True)
    assert r.returncode == 0, f"driver failed: {r.stderr}"
    assert RUN.exists(), "run file missing"


def test_11_generations():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert len(data["generations"]) == 11, f"want 11 gens, got {len(data['generations'])}"


def test_best_lt_g0():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["best_test_sse"] < data["g0_test_sse"], \
        f"best({data['best_test_sse']}) must be < G0({data['g0_test_sse']})"


def test_saturation_detected():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["saturation_detected"], "saturation (last 3 gens same) must be detected"


def test_verdict():
    data = json.loads(RUN.read_text(encoding="utf-8"))
    assert data["verdict"] == "MODIFIER_GROWTH_CURVE_PASS_SCOPED", f"verdict={data['verdict']}"
