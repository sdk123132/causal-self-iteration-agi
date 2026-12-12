"""Windows-side orchestration for experiments executed on the RDK S100."""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOST = "192.168.214.9"
DEFAULT_USER = "sunrise"
DEFAULT_KEY = str(Path.home() / ".ssh" / "id_ed25519_s100")
DEFAULT_WORKSPACE = "/home/sunrise/13_因果自迭代AGI"
SYNC_PATHS = (
    "src",
    "tests",
    "scripts",
    "logs/automation",
    "docs",
    "results",
    "00_CHARTER.md",
    "01_ARCHITECTURE.md",
    "02_ROADMAP.md",
    "PROGRESS.md",
    "README.md",
    "AGENTS.md",
    "AUTOMATION.md",
    "automation.json",
)
EXCLUDED_PARTS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    "remote_runs",
    "remote_thermal",
}
EXCLUDED_NAMES = {
    "auto-state.json",
    "AUTOWORK.md",
    "iterations.jsonl",
    "fallback_runs.jsonl",
    "handoff.json",
    "round.guard",
    "STOP",
}


def load_remote() -> dict[str, str]:
    config_path = ROOT / "automation.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    remote = config.get("execution_policy", {}).get("remote", {})
    return {
        "host": str(remote.get("host", DEFAULT_HOST)),
        "user": str(remote.get("user", DEFAULT_USER)),
        "key": str(remote.get("ssh_key", DEFAULT_KEY)),
        "workspace": str(remote.get("workspace", DEFAULT_WORKSPACE)),
    }


def ssh_base(remote: dict[str, str]) -> list[str]:
    executable = shutil.which("ssh")
    if not executable:
        raise RuntimeError("ssh executable not found")
    return [
        executable,
        "-i", remote["key"],
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=8",
        f"{remote['user']}@{remote['host']}",
    ]


def _archive_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    path = Path(info.name)
    if any(part in EXCLUDED_PARTS for part in path.parts):
        return None
    if path.name in EXCLUDED_NAMES or path.name.startswith("round.lock"):
        return None
    if path.suffix in {".pyc", ".pyo"}:
        return None
    return info


def sync(remote: dict[str, str]) -> int:
    buffer = io.BytesIO()
    included: list[str] = []
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in SYNC_PATHS:
            path = ROOT / name
            if not path.exists():
                continue
            archive.add(path, arcname=name, filter=_archive_filter)
            included.append(name)
    if not included:
        raise RuntimeError("no sync paths found")
    command = f"mkdir -p {shlex.quote(remote['workspace'])} && tar -xzf - -C {shlex.quote(remote['workspace'])}"
    result = subprocess.run(
        ssh_base(remote) + [command],
        input=buffer.getvalue(),
        capture_output=True,
        timeout=180,
    )
    if result.returncode != 0:
        sys.stderr.buffer.write(result.stderr)
        raise RuntimeError(f"remote sync failed with exit code {result.returncode}")
    print(json.dumps({
        "event": "sync_ok",
        "host": remote["host"],
        "workspace": remote["workspace"],
        "paths": included,
        "archive_bytes": len(buffer.getvalue()),
    }, ensure_ascii=False, sort_keys=True))
    return 0


def doctor(remote: dict[str, str]) -> int:
    command = f"cd {shlex.quote(remote['workspace'])} && python3 scripts/s100_thermal_guard.py --doctor"
    result = subprocess.run(
        ssh_base(remote) + [command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    print(result.stdout, end="")
    if result.stderr:
        sys.stderr.write(result.stderr)
    return result.returncode


def run(remote: dict[str, str], command: list[str], no_sync: bool, timeout: int | None) -> int:
    if not command:
        raise ValueError("run requires a command")
    if not no_sync:
        sync(remote)
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    log_dir = ROOT / "logs" / "automation" / "remote_runs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_id}.log"
    trace = f"logs/automation/remote_thermal/{run_id}.jsonl"
    timeout_arg = f"--timeout-seconds {timeout}" if timeout is not None else ""
    config = json.loads((ROOT / "automation.json").read_text(encoding="utf-8"))
    fan_pwm = config.get("execution_policy", {}).get("thermal", {}).get("fan_pwm_high")
    fan_arg = f"--fan-pwm {int(fan_pwm)}" if fan_pwm is not None else ""
    remote_command = (
        f"cd {shlex.quote(remote['workspace'])} && "
        "PYTHONDONTWRITEBYTECODE=1 python3 scripts/s100_thermal_guard.py "
        f"--trace {shlex.quote(trace)} {fan_arg} {timeout_arg} -- {shlex.join(command)}"
    )
    with log_path.open("wb") as log:
        result = subprocess.run(
            ssh_base(remote) + [remote_command],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout + 60 if timeout is not None else None,
        )
    tail = log_path.read_bytes()[-12000:].decode("utf-8", "replace")
    print(tail, end="" if tail.endswith("\n") else "\n")
    print(json.dumps({
        "event": "remote_run_finished",
        "run_id": run_id,
        "returncode": result.returncode,
        "log": str(log_path.relative_to(ROOT)),
        "remote_trace": trace,
    }, ensure_ascii=False, sort_keys=True))
    return result.returncode


def _safe_member(name: str) -> bool:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        return False
    if path.parts[:1] == ("results",):
        return True
    return path.parts[:3] == ("logs", "automation", "remote_thermal")


def pull(remote: dict[str, str]) -> int:
    command = (
        f"cd {shlex.quote(remote['workspace'])} && "
        "if [ -d logs/automation/remote_thermal ]; then "
        "tar -czf - results logs/automation/remote_thermal; "
        "else tar -czf - results; fi"
    )
    result = subprocess.run(
        ssh_base(remote) + [command],
        capture_output=True,
        timeout=180,
    )
    if result.returncode != 0:
        sys.stderr.buffer.write(result.stderr)
        raise RuntimeError(f"remote pull failed with exit code {result.returncode}")
    copied = 0
    skipped = 0
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:gz") as archive:
        for member in archive.getmembers():
            if not _safe_member(member.name):
                raise RuntimeError(f"unsafe archive member: {member.name}")
            target = ROOT / member.name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            data = archive.extractfile(member)
            if data is None:
                continue
            payload = data.read()
            if target.exists():
                if target.read_bytes() == payload:
                    skipped += 1
                    continue
                raise FileExistsError(f"refusing to overwrite differing evidence: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            copied += 1
    print(json.dumps({
        "event": "pull_ok",
        "host": remote["host"],
        "copied": copied,
        "identical_skipped": skipped,
    }, ensure_ascii=False, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor")
    sub.add_parser("sync")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--no-sync", action="store_true")
    run_parser.add_argument("--timeout", type=int)
    run_parser.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("pull")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    remote = load_remote()
    if args.action == "doctor":
        return doctor(remote)
    if args.action == "sync":
        return sync(remote)
    if args.action == "pull":
        return pull(remote)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    return run(remote, command, args.no_sync, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
