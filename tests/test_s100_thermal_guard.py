from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "s100_thermal_guard", ROOT / "scripts" / "s100_thermal_guard.py"
)
guard = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(guard)

# 进程组终止（run() → _terminate() → os.killpg）仅 POSIX 可用；
# Windows 无 os.killpg，涉及真实终止路径的两项按平台 skipped（非逻辑失败）。
_POSIX_PROCESS_GROUP = pytest.mark.skipif(
    not hasattr(os, "killpg"),
    reason="需要 POSIX 进程组信号 os.killpg；当前平台（Windows）不支持",
)


def test_should_abort_temperature_boundary() -> None:
    assert guard.should_abort(45.999, 3000, 46.0, 1000) is None
    assert guard.should_abort(46.0, 3000, 46.0, 1000) == "temperature"


def test_should_abort_fan_boundary() -> None:
    assert guard.should_abort(40.0, 1000, 46.0, 1000) is None
    assert guard.should_abort(40.0, 999, 46.0, 1000) == "fan"
    assert guard.should_abort(40.0, None, 46.0, 1000) == "fan"


def test_temperature_has_priority_over_fan() -> None:
    assert guard.should_abort(47.0, 0, 46.0, 1000) == "temperature"


def test_set_fan_pwm_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        guard.set_fan_pwm(0)
    with pytest.raises(ValueError):
        guard.set_fan_pwm(256)


def test_set_fan_pwm_uses_fixed_sysfs_path(monkeypatch) -> None:
    calls = []

    def fake_run(command, check):
        calls.append((command, check))

    monkeypatch.setattr(guard.subprocess, "run", fake_run)
    guard.set_fan_pwm(255)
    assert calls[0][1] is True
    assert guard.FAN_PWM_PATH in calls[0][0][-1]


@_POSIX_PROCESS_GROUP
def test_run_aborts_process_group_on_simulated_overtemp(monkeypatch, tmp_path) -> None:
    calls = 0

    def fake_sample():
        nonlocal calls
        calls += 1
        temperature = 40.0 if calls == 1 else 47.0
        return {"test": temperature}, 3000, temperature

    monkeypatch.setattr(guard, "_sample", fake_sample)
    trace = tmp_path / "thermal.jsonl"
    args = guard.build_parser().parse_args([
        "--trace", str(trace),
        "--", sys.executable, "-c", "import time; time.sleep(30)",
    ])
    assert guard.run(args) == 125
    assert trace.exists()
    assert "abort_reason" in trace.read_text(encoding="utf-8")


@_POSIX_PROCESS_GROUP
def test_run_terminates_on_timeout(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(guard, "_sample", lambda: ({"test": 40.0}, 3000, 40.0))
    trace = tmp_path / "timeout.jsonl"
    args = guard.build_parser().parse_args([
        "--timeout-seconds", "0.1",
        "--trace", str(trace),
        "--", sys.executable, "-c", "import time; time.sleep(30)",
    ])
    assert guard.run(args) == 125
    assert '"abort_reason": "timeout"' in trace.read_text(encoding="utf-8")
