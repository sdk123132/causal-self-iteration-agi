"""Run a command on the S100 with thermal and fan protection."""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

WARN_C = 44.0
ABORT_C = 46.0
CRITICAL_C = 47.0
FAN_MIN_RPM = 1000
FAN_PWM_PATH = "/sys/class/hwmon/hwmon1/pwm1"
POLL_SECONDS = 2.0
COOLDOWN_SECONDS = 90.0
TERMINATE_GRACE_SECONDS = 5.0


def read_temperatures() -> dict[str, float]:
    values: dict[str, float] = {}
    for zone in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            name = Path(zone, "type").read_text(encoding="utf-8").strip()
            raw = Path(zone, "temp").read_text(encoding="utf-8").strip()
            values[name or Path(zone).name] = int(raw) / 1000.0
        except (OSError, ValueError):
            continue
    return values


def read_fan_rpm() -> int | None:
    for path in sorted(glob.glob("/sys/class/hwmon/hwmon*/fan*_input")):
        try:
            return int(Path(path).read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
    return None


def set_fan_pwm(value: int | None) -> None:
    if value is None:
        return
    if not 1 <= value <= 255:
        raise ValueError("fan PWM must be in 1..255")
    subprocess.run(
        ["sudo", "-n", "sh", "-c", f"printf '%s\\n' {value} > {FAN_PWM_PATH}"],
        check=True,
    )


def should_abort(max_temp_c: float, fan_rpm: int | None, abort_c: float, fan_min_rpm: int) -> str | None:
    if max_temp_c >= abort_c:
        return "temperature"
    if fan_rpm is None or fan_rpm < fan_min_rpm:
        return "fan"
    return None


def _append_trace(path: Path | None, row: dict[str, object]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _sample() -> tuple[dict[str, float], int | None, float]:
    temps = read_temperatures()
    fan = read_fan_rpm()
    maximum = max(temps.values(), default=-273.15)
    return temps, fan, maximum


def _wait_until_cool(args: argparse.Namespace) -> None:
    deadline = time.monotonic() + args.cooldown_seconds
    while time.monotonic() < deadline:
        temps, fan, maximum = _sample()
        print(json.dumps({
            "event": "cooldown",
            "max_temp_c": maximum,
            "fan_rpm": fan,
            "temperatures_c": temps,
        }, ensure_ascii=False, sort_keys=True), flush=True)
        reason = should_abort(maximum, fan, args.abort_c, args.fan_min_rpm)
        if reason is None and maximum < args.warn_c:
            return
        time.sleep(args.poll_seconds)
    raise RuntimeError("cooldown timeout; device is not safe to start")


def _terminate(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=TERMINATE_GRACE_SECONDS)


def doctor(args: argparse.Namespace) -> int:
    temps, fan, maximum = _sample()
    reason = should_abort(maximum, fan, args.abort_c, args.fan_min_rpm)
    total_memory = shutil.disk_usage("/").total
    free_memory = shutil.disk_usage("/").free
    payload = {
        "ok": reason is None and bool(temps),
        "abort_reason": reason,
        "max_temp_c": maximum,
        "temperatures_c": temps,
        "fan_rpm": fan,
        "disk_total_bytes": total_memory,
        "disk_free_bytes": free_memory,
        "thresholds": {
            "warn_c": args.warn_c,
            "abort_c": args.abort_c,
            "critical_c": args.critical_c,
            "fan_min_rpm": args.fan_min_rpm,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0 if payload["ok"] else 125


def run(args: argparse.Namespace) -> int:
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command:
        raise ValueError("a command is required")
    set_fan_pwm(args.fan_pwm)
    if args.fan_pwm is not None:
        time.sleep(2)
    temps, fan, maximum = _sample()
    if not temps:
        raise RuntimeError("no thermal zones found")
    reason = should_abort(maximum, fan, args.abort_c, args.fan_min_rpm)
    if reason is not None:
        print(json.dumps({
            "event": "preflight_refused",
            "reason": reason,
            "max_temp_c": maximum,
            "fan_rpm": fan,
        }, ensure_ascii=False, sort_keys=True), flush=True)
        return 125
    if maximum >= args.warn_c:
        _wait_until_cool(args)

    trace_path = Path(args.trace) if args.trace else None
    started = time.time()
    _append_trace(trace_path, {
        "ts": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "event": "begin",
        "pid": os.getpid(),
        "command": args.command,
        "temperatures_c": temps,
        "fan_rpm": fan,
        "fan_pwm": args.fan_pwm,
        "max_temp_c": maximum,
    })
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    process = subprocess.Popen(
        args.command,
        env=env,
        start_new_session=True,
    )
    abort_reason = None
    deadline = (
        time.monotonic() + args.timeout_seconds
        if args.timeout_seconds is not None
        else None
    )
    next_sample = 0.0
    while True:
        now = time.monotonic()
        if now >= next_sample:
            temps, fan, maximum = _sample()
            abort_reason = should_abort(maximum, fan, args.abort_c, args.fan_min_rpm)
            _append_trace(trace_path, {
                "ts": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "event": "sample",
                "pid": process.pid,
                "returncode": process.poll(),
                "temperatures_c": temps,
                "fan_rpm": fan,
                "max_temp_c": maximum,
                "abort_reason": abort_reason,
            })
            if maximum >= args.warn_c:
                print(json.dumps({
                    "event": "thermal_warning",
                    "max_temp_c": maximum,
                    "fan_rpm": fan,
                }, ensure_ascii=False, sort_keys=True), flush=True)
            next_sample = now + args.poll_seconds
        if abort_reason is not None:
            _terminate(process)
            break
        if deadline is not None and time.monotonic() >= deadline:
            abort_reason = "timeout"
            _terminate(process)
            break
        if process.poll() is not None:
            break
        time.sleep(min(0.2, args.poll_seconds))

    returncode = process.wait()
    temps, fan, maximum = _sample()
    summary = {
        "event": "end",
        "pid": process.pid,
        "returncode": returncode,
        "abort_reason": abort_reason,
        "elapsed_seconds": round(time.time() - started, 3),
        "temperatures_c": temps,
        "fan_rpm": fan,
        "fan_pwm": args.fan_pwm,
        "max_temp_c": maximum,
    }
    _append_trace(trace_path, summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
    if abort_reason is not None:
        return 125
    return returncode if returncode >= 0 else 128 - returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warn-c", type=float, default=WARN_C)
    parser.add_argument("--abort-c", type=float, default=ABORT_C)
    parser.add_argument("--critical-c", type=float, default=CRITICAL_C)
    parser.add_argument("--fan-min-rpm", type=int, default=FAN_MIN_RPM)
    parser.add_argument("--fan-pwm", type=int)
    parser.add_argument("--poll-seconds", type=float, default=POLL_SECONDS)
    parser.add_argument("--cooldown-seconds", type=float, default=COOLDOWN_SECONDS)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--trace")
    parser.add_argument("--doctor", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if args.doctor:
        return doctor(args)
    if not args.command:
        parser.error("a command is required")
    if args.abort_c <= args.warn_c or args.critical_c < args.abort_c:
        parser.error("thresholds must satisfy warn_c < abort_c <= critical_c")
    if args.timeout_seconds is not None and args.timeout_seconds <= 0:
        parser.error("timeout-seconds must be positive")
    if args.fan_pwm is not None and not 1 <= args.fan_pwm <= 255:
        parser.error("fan-pwm must be in 1..255")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
