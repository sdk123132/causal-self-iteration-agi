"""13 号项目无人值守研究驱动器。

只处理确定性事务：STOP、点火锁与心跳、文档编号、后台作业台账、
迭代记录和状态接续。研究判断属于代理，纪律见 AUTOMATION.md。
仅使用 Python 标准库。
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE = ROOT / "auto-state.json"
DOCS = ROOT / "docs"
LOG_DIR = ROOT / "logs" / "automation"
LOCK = LOG_DIR / "round.lock"
GUARD = LOG_DIR / "round.guard"
ITERATIONS = LOG_DIR / "iterations.jsonl"
HANDOFF = LOG_DIR / "handoff.json"
STOP = ROOT / "STOP"
LOCK_STALE_SECONDS = 11 * 60
OUTCOMES = {"DONE", "PROGRESS", "BLOCKED", "NEGATIVE"}
JOB_END_STATES = {"done", "failed", "negative", "cancelled"}
JOB_ID = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def iso(value: dt.datetime) -> str:
    return value.isoformat(timespec="seconds")


def parse_time(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value)


def atomic_write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path: pathlib.Path, value: object) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


@contextlib.contextmanager
def lock_guard():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(GUARD, os.O_RDWR | os.O_CREAT, 0o600)
    locked = False
    try:
        if os.name == "nt":
            import msvcrt

            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        locked = True
        yield
    finally:
        try:
            if locked:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def default_state() -> dict:
    return {
        "schema_version": 1,
        "project": "13_因果自迭代AGI",
        "phase": "M0",
        "current_unit": "M0-1",
        "next_unit": "实现受限 AST 与统一 Node，并建立第一批契约测试",
        "docs_cursor": 1,
        "last_doc_claim": 1,
        "last_run": None,
        "last_outcome": None,
        "jobs": {},
    }


def load_state() -> dict:
    state = default_state()
    if STATE.exists():
        loaded = json.loads(STATE.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("auto-state.json 顶层必须是对象")
        state.update(loaded)
    state.setdefault("jobs", {})
    return state


def save_state(state: dict) -> None:
    save_json(STATE, state)


def read_lock() -> dict | None:
    if not LOCK.exists():
        return None
    try:
        raw = json.loads(LOCK.read_text(encoding="utf-8"))
        token = raw["token"]
        timestamp = parse_time(raw["ts"])
        age = (now() - timestamp).total_seconds()
        return {
            "token": token,
            "ts": raw["ts"],
            "pid": raw.get("pid"),
            "age_seconds": age,
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return {"token": None, "ts": None, "pid": None, "age_seconds": float("inf")}


def create_lock(token: str) -> bool:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"token": token, "ts": iso(now()), "pid": os.getpid()},
        ensure_ascii=False,
    )
    try:
        fd = os.open(LOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return True


def acquire_lock() -> tuple[str | None, dict | None]:
    with lock_guard():
        for _ in range(3):
            current = read_lock()
            if current and current["age_seconds"] < LOCK_STALE_SECONDS:
                return None, current
            token = uuid.uuid4().hex
            if current is None:
                if create_lock(token):
                    return token, None
                continue
            stale = LOCK.with_name(f"round.lock.stale.{uuid.uuid4().hex}")
            try:
                os.replace(LOCK, stale)
            except OSError:
                continue
            if create_lock(token):
                return token, None
            return None, read_lock()
        return None, read_lock()


def _owned_lock(token: str | None) -> dict | None:
    if not token:
        return None
    current = read_lock()
    if not current or current.get("token") != token:
        return None
    return current


def owned_lock(token: str | None) -> dict | None:
    with lock_guard():
        return _owned_lock(token)


def _require_owner(token: str | None) -> dict:
    current = _owned_lock(token)
    if current is None:
        raise PermissionError("TOKEN 无效、锁已释放或锁已易主；拒绝写入")
    return current


def require_owner(token: str | None) -> dict:
    with lock_guard():
        return _require_owner(token)


def heartbeat(token: str) -> None:
    with lock_guard():
        _require_owner(token)
        save_json(LOCK, {"token": token, "ts": iso(now()), "pid": os.getpid()})


def release_lock(token: str) -> None:
    with lock_guard():
        _require_owner(token)
        LOCK.unlink(missing_ok=True)


def docs_max() -> int:
    result = 0
    if DOCS.exists():
        for path in DOCS.glob("*.md"):
            match = re.match(r"^(\d+)(?:_|\.md$)", path.name)
            if match:
                result = max(result, int(match.group(1)))
    return result


def append_iteration(row: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with ITERATIONS.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def print_status(state: dict) -> None:
    next_doc = max(
        docs_max() + 1,
        int(state.get("docs_cursor", 0)) + 1,
        int(state.get("last_doc_claim", 0)) + 1,
    )
    print(f"NOW {iso(now())}")
    print(f"PHASE {state.get('phase')} CURRENT_UNIT {state.get('current_unit')}")
    print(f"NEXT_UNIT {state.get('next_unit')}")
    print(f"NEXT_DOC {next_doc:04d}")
    running = sorted(
        key for key, value in state.get("jobs", {}).items()
        if value.get("status") == "running"
    )
    print(f"JOBS running={running}")
    print(f"LAST_RUN {json.dumps(state.get('last_run'), ensure_ascii=False)}")
    if ITERATIONS.exists():
        lines = ITERATIONS.read_text(encoding="utf-8").splitlines()[-3:]
        for line in lines:
            print(f"ITER {line[:1000]}")
    print("REMINDER 每轮一个单元；收割优先；预注册先于实验；测试如实；收尾 iteration + lock-release")


def cmd_status(args: argparse.Namespace) -> int:
    if STOP.exists():
        if args.token:
            try:
                release_lock(args.token)
            except PermissionError:
                print("STOP_FIRE — 根目录存在 STOP，不开始工作；无效 TOKEN 未释放锁。")
            else:
                print("STOP_FIRE — 已释放本点火锁。")
        else:
            print("STOP_FIRE — 根目录存在 STOP，不开始工作。")
        return 3
    if not args.no_lock:
        if args.token:
            try:
                heartbeat(args.token)
            except PermissionError as exc:
                print(f"SKIP_FIRE — {exc}")
                return 2
            token = args.token
        else:
            token, held = acquire_lock()
            if token is None:
                age = (held or {}).get("age_seconds", 0) / 60
                print(
                    f"SKIP_FIRE — 上一轮仍在工（锁持有者 {(held or {}).get('token')}，"
                    f"心跳距今 {age:.1f} 分钟）。本点火零写入退出，下一次补位。"
                )
                return 2
        print(f"TOKEN {token}")
    print_status(load_state())
    return 0


def cmd_lock_release(args: argparse.Namespace) -> int:
    try:
        release_lock(args.token)
    except PermissionError as exc:
        print(f"RELEASE_REFUSE — {exc}", file=sys.stderr)
        return 1
    print("LOCK_RELEASED")
    return 0


def cmd_claim_doc(args: argparse.Namespace) -> int:
    try:
        require_owner(args.token)
    except PermissionError as exc:
        print(f"CLAIM_REFUSE — {exc}", file=sys.stderr)
        return 2
    if not 1 <= args.n <= 20:
        print("CLAIM_REFUSE — n 必须在 1..20", file=sys.stderr)
        return 1
    state = load_state()
    start = max(
        docs_max() + 1,
        int(state.get("docs_cursor", 0)) + 1,
        int(state.get("last_doc_claim", 0)) + 1,
    )
    claimed = list(range(start, start + args.n))
    state["last_doc_claim"] = claimed[-1]
    state.setdefault("doc_claims", []).append({
        "ts": iso(now()), "docs": claimed, "note": args.note or "",
    })
    save_state(state)
    print("CLAIMED_DOCS " + ",".join(f"{number:04d}" for number in claimed))
    return 0


def cmd_job_start(args: argparse.Namespace) -> int:
    try:
        require_owner(args.token)
    except PermissionError as exc:
        print(f"JOB_REFUSE — {exc}", file=sys.stderr)
        return 2
    if not JOB_ID.fullmatch(args.id):
        print("JOB_REFUSE — id 只能含字母、数字、点、下划线、连字符", file=sys.stderr)
        return 1
    state = load_state()
    job = state["jobs"].get(args.id, {})
    if job.get("status") == "running":
        print(f"JOB_REFUSE — {args.id} 已在 running", file=sys.stderr)
        return 1
    state["jobs"][args.id] = {
        "status": "running",
        "desc": args.desc or "",
        "log": args.log or "",
        "started": iso(now()),
        "pid": args.pid,
    }
    save_state(state)
    print(f"JOB {args.id} running")
    return 0


def cmd_job_end(args: argparse.Namespace) -> int:
    try:
        require_owner(args.token)
    except PermissionError as exc:
        print(f"JOB_REFUSE — {exc}", file=sys.stderr)
        return 2
    state = load_state()
    job = state["jobs"].get(args.id)
    if not job:
        print(f"JOB_REFUSE — 未登记 {args.id}", file=sys.stderr)
        return 1
    job["status"] = args.status
    job["ended"] = iso(now())
    if args.note:
        job["end_note"] = args.note
    save_state(state)
    print(f"JOB {args.id} {args.status}")
    return 0


def cmd_iteration(args: argparse.Namespace) -> int:
    try:
        require_owner(args.token)
    except PermissionError as exc:
        print(f"ITERATION_REFUSE — {exc}", file=sys.stderr)
        return 2
    if args.outcome not in OUTCOMES:
        print(f"ITERATION_REFUSE — outcome 必须为 {sorted(OUTCOMES)}", file=sys.stderr)
        return 1
    state = load_state()
    row = {
        "ts": iso(now()),
        "unit": args.unit,
        "outcome": args.outcome,
        "note": args.note,
        "next_unit": args.next_unit or state.get("next_unit"),
        "phase": args.phase or state.get("phase"),
        "doc": args.doc,
    }
    append_iteration(row)
    state["last_run"] = row
    state["last_outcome"] = args.outcome
    state["current_unit"] = args.unit
    if args.next_unit:
        state["next_unit"] = args.next_unit
    if args.phase:
        state["phase"] = args.phase
    if args.doc is not None:
        state["docs_cursor"] = max(int(state.get("docs_cursor", 0)), args.doc)
    save_state(state)
    heartbeat(args.token)
    print("ITERATION_OK")
    return 0


def cmd_handoff(args: argparse.Namespace) -> int:
    try:
        require_owner(args.token)
    except PermissionError as exc:
        print(f"HANDOFF_REFUSE — {exc}", file=sys.stderr)
        return 2
    state = load_state()
    next_unit = args.next_unit or state.get("next_unit")
    snapshot = {
        "ts": iso(now()),
        "reason": args.reason,
        "phase": state.get("phase"),
        "current_unit": state.get("current_unit"),
        "next_unit": next_unit,
        "last_run": state.get("last_run"),
        "jobs": state.get("jobs", {}),
        "evidence": args.evidence,
        "estimated_context_tokens": args.estimated_context_tokens,
    }
    save_json(HANDOFF, snapshot)
    state["next_unit"] = next_unit
    save_state(state)
    heartbeat(args.token)
    print(f"HANDOFF_OK {HANDOFF} — 锁仍由本对话持有；确认 one-shot cron 后再释放")
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    del args
    global STATE, DOCS, LOG_DIR, LOCK, GUARD, ITERATIONS, HANDOFF, STOP
    originals = STATE, DOCS, LOG_DIR, LOCK, GUARD, ITERATIONS, HANDOFF, STOP
    checks: list[tuple[str, bool]] = []
    try:
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            STATE = root / "auto-state.json"
            DOCS = root / "docs"
            LOG_DIR = root / "logs" / "automation"
            LOCK = LOG_DIR / "round.lock"
            GUARD = LOG_DIR / "round.guard"
            ITERATIONS = LOG_DIR / "iterations.jsonl"
            HANDOFF = LOG_DIR / "handoff.json"
            STOP = root / "STOP"
            DOCS.mkdir(parents=True)
            (DOCS / "0001_seed.md").write_text("seed\n", encoding="utf-8")
            save_state(default_state())

            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                code = cmd_status(argparse.Namespace(token=None, no_lock=False))
            token_match = re.search(r"TOKEN ([0-9a-f]{32})", stream.getvalue())
            checks.append(("initial-status", code == 0 and token_match is not None))
            token = token_match.group(1) if token_match else ""

            with contextlib.redirect_stdout(io.StringIO()):
                busy_code = cmd_status(argparse.Namespace(token=None, no_lock=False))
            checks.append(("busy-skip", busy_code == 2))

            before = LOCK.read_text(encoding="utf-8")
            wrong_code = cmd_lock_release(argparse.Namespace(token="wrong"))
            checks.append(("wrong-release-refused", wrong_code == 1 and LOCK.read_text(encoding="utf-8") == before))

            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                claim_code = cmd_claim_doc(argparse.Namespace(token=token, n=2, note="selftest"))
            checks.append(("doc-claim", claim_code == 0 and "0002,0003" in stream.getvalue()))

            iteration_code = cmd_iteration(argparse.Namespace(
                token=token, unit="selftest", outcome="PROGRESS", note="ok",
                next_unit="next", phase="M0", doc=None,
            ))
            state = load_state()
            checks.append(("iteration", iteration_code == 0 and state["next_unit"] == "next" and ITERATIONS.exists()))

            handoff_code = cmd_handoff(argparse.Namespace(
                token=token, reason="context_threshold", next_unit="next",
                evidence="selftest", estimated_context_tokens=90000,
            ))
            handoff = json.loads(HANDOFF.read_text(encoding="utf-8"))
            checks.append((
                "handoff",
                handoff_code == 0
                and handoff["next_unit"] == "next"
                and handoff["estimated_context_tokens"] == 90000
                and owned_lock(token) is not None,
            ))

            start_code = cmd_job_start(argparse.Namespace(
                token=token, id="job-1", desc="test", log="test.log", pid=None,
            ))
            end_code = cmd_job_end(argparse.Namespace(
                token=token, id="job-1", status="done", note="ok",
            ))
            checks.append((
                "job-lifecycle",
                start_code == 0
                and end_code == 0
                and load_state()["jobs"]["job-1"]["status"] == "done",
            ))
            checks.append(("owner-release", cmd_lock_release(argparse.Namespace(token=token)) == 0 and not LOCK.exists()))

            save_json(LOCK, {"token": "stale", "ts": iso(now() - dt.timedelta(minutes=12)), "pid": 0})
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                stale_code = cmd_status(argparse.Namespace(token=None, no_lock=False))
            checks.append(("stale-takeover", stale_code == 0 and "TOKEN " in stream.getvalue()))
            current = read_lock()
            if current:
                cmd_lock_release(argparse.Namespace(token=current["token"]))

            STOP.write_text("", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                stop_code = cmd_status(argparse.Namespace(token=None, no_lock=False))
            checks.append(("stop-fire", stop_code == 3 and not LOCK.exists()))
    finally:
        STATE, DOCS, LOG_DIR, LOCK, GUARD, ITERATIONS, HANDOFF, STOP = originals

    for name, passed in checks:
        print(f"selftest {name}: {'PASS' if passed else 'FAIL'}")
    all_ok = all(passed for _, passed in checks) and len(checks) == 10
    print(f"SELFTEST {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    command = sub.add_parser("status")
    command.add_argument("--token")
    command.add_argument("--no-lock", action="store_true")
    command.set_defaults(fn=cmd_status)

    command = sub.add_parser("lock-release")
    command.add_argument("--token", required=True)
    command.set_defaults(fn=cmd_lock_release)

    command = sub.add_parser("claim-doc")
    command.add_argument("--token", required=True)
    command.add_argument("--n", type=int, default=1)
    command.add_argument("--note", default="")
    command.set_defaults(fn=cmd_claim_doc)

    command = sub.add_parser("job-start")
    command.add_argument("--token", required=True)
    command.add_argument("--id", required=True)
    command.add_argument("--desc", default="")
    command.add_argument("--log", default="")
    command.add_argument("--pid", type=int)
    command.set_defaults(fn=cmd_job_start)

    command = sub.add_parser("job-end")
    command.add_argument("--token", required=True)
    command.add_argument("--id", required=True)
    command.add_argument("--status", choices=sorted(JOB_END_STATES), required=True)
    command.add_argument("--note", default="")
    command.set_defaults(fn=cmd_job_end)

    command = sub.add_parser("iteration")
    command.add_argument("--token", required=True)
    command.add_argument("--unit", required=True)
    command.add_argument("--outcome", choices=sorted(OUTCOMES), required=True)
    command.add_argument("--note", required=True)
    command.add_argument("--next-unit")
    command.add_argument("--phase", choices=["M0", "M1", "M2", "M3+"])
    command.add_argument("--doc", type=int)
    command.set_defaults(fn=cmd_iteration)

    command = sub.add_parser("handoff")
    command.add_argument("--token", required=True)
    command.add_argument("--reason", choices=["context_threshold", "primary_loss"], required=True)
    command.add_argument("--next-unit")
    command.add_argument("--evidence", required=True)
    command.add_argument("--estimated-context-tokens", type=int, required=True)
    command.set_defaults(fn=cmd_handoff)

    command = sub.add_parser("selftest")
    command.set_defaults(fn=cmd_selftest)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"DRIVER_ERROR — {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
