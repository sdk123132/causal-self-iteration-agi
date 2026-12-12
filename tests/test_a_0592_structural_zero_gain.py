"""Contract tests for 0592 structural zero-gain driver. Red-first."""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "logs" / "automation" / "a_0592_structural_zero_gain_driver.py"


def test_driver_exists():
    assert DRIVER.exists(), "driver must exist (red: missing before implementation)"


def test_run_produces_byte_identical_runs():
    out = subprocess.run(
        [sys.executable, str(DRIVER)],
        capture_output=True, text=True, cwd=str(ROOT), encoding="utf-8"
    )
    assert out.returncode == 0, out.stderr
    import json
    r1 = json.loads((ROOT / "results" / "0592_structural_zero_gain_run1.json").read_text(encoding="utf-8"))
    r2 = json.loads((ROOT / "results" / "0592_structural_zero_gain_run2.json").read_text(encoding="utf-8"))
    assert r1 == r2, "run1 must byte-equal run2"
    assert r1["byte_identical"] is True


def test_h_verified_on_both_sets():
    import json
    r1 = json.loads((ROOT / "results" / "0592_structural_zero_gain_run1.json").read_text(encoding="utf-8"))
    assert r1["o1"]["all_gain_zero_exact"] is True
    assert r1["o2"]["all_gain_zero_exact"] is True
    assert r1["h_verified"] is True


def test_o1_mixed_leaf_identified():
    import json
    r1 = json.loads((ROOT / "results" / "0592_structural_zero_gain_run1.json").read_text(encoding="utf-8"))
    mixed = [lf for lf in r1["o1"]["leaves"] if lf["mixed"]]
    assert len(mixed) >= 1, "O1 must have at least one mixed leaf (R leaf P5+P6)"
    for lf in mixed:
        assert lf["max_gain_over_all_splits"] == "0", f"mixed leaf {lf['path']} gain must be exactly 0"
