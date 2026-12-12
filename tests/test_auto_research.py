"""自动化驱动器回归入口；详细故障场景由驱动器在临时目录内自检。"""

import argparse
import datetime as dt
import threading
from concurrent.futures import ThreadPoolExecutor

from scripts import auto_research


def test_auto_research_selftest() -> None:
    assert auto_research.main(["selftest"]) == 0


def _isolate_lock(monkeypatch, tmp_path):
    log_dir = tmp_path / "logs" / "automation"
    lock = log_dir / "round.lock"
    monkeypatch.setattr(auto_research, "LOG_DIR", log_dir)
    monkeypatch.setattr(auto_research, "LOCK", lock)
    monkeypatch.setattr(auto_research, "STOP", tmp_path / "STOP")
    monkeypatch.setattr(auto_research, "GUARD", log_dir / "round.guard", raising=False)
    return lock


def _stale_lock(lock, token):
    auto_research.save_json(lock, {
        "token": token,
        "ts": auto_research.iso(auto_research.now() - dt.timedelta(minutes=12)),
        "pid": 0,
    })


def test_stale_takeover_cannot_interleave_with_old_heartbeat(monkeypatch, tmp_path):
    lock = _isolate_lock(monkeypatch, tmp_path)
    old_token = "a" * 32
    _stale_lock(lock, old_token)
    entered = threading.Event()
    proceed = threading.Event()
    created = threading.Event()
    original_write = auto_research.atomic_write
    original_create = auto_research.create_lock

    def paused_write(path, text):
        if path == lock:
            entered.set()
            assert proceed.wait(5)
        return original_write(path, text)

    def observed_create(token):
        result = original_create(token)
        if result:
            created.set()
        return result

    monkeypatch.setattr(auto_research, "atomic_write", paused_write)
    monkeypatch.setattr(auto_research, "create_lock", observed_create)
    with ThreadPoolExecutor(max_workers=2) as pool:
        heartbeat = pool.submit(auto_research.heartbeat, old_token)
        assert entered.wait(5)
        takeover = pool.submit(auto_research.acquire_lock)
        created.wait(1)
        proceed.set()
        heartbeat.result(5)
        new_token, _ = takeover.result(5)

    assert new_token is None
    assert auto_research.read_lock()["token"] == old_token
    assert auto_research.read_lock()["age_seconds"] < auto_research.LOCK_STALE_SECONDS


def test_stale_takeover_cannot_be_deleted_by_old_release(monkeypatch, tmp_path):
    lock = _isolate_lock(monkeypatch, tmp_path)
    old_token = "b" * 32
    _stale_lock(lock, old_token)
    checked = threading.Event()
    proceed = threading.Event()
    created = threading.Event()
    original_read = auto_research.read_lock
    original_create = auto_research.create_lock
    paused = False

    def paused_read():
        nonlocal paused
        current = original_read()
        if threading.current_thread().name.startswith("release") and not paused:
            paused = True
            checked.set()
            assert proceed.wait(5)
        return current

    def observed_create(token):
        result = original_create(token)
        if result:
            created.set()
        return result

    monkeypatch.setattr(auto_research, "read_lock", paused_read)
    monkeypatch.setattr(auto_research, "create_lock", observed_create)
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="release") as pool:
        release = pool.submit(
            auto_research.cmd_lock_release,
            argparse.Namespace(token=old_token),
        )
        assert checked.wait(5)
        takeover = pool.submit(auto_research.acquire_lock)
        created.wait(1)
        proceed.set()
        assert release.result(5) == 0
        new_token, _ = takeover.result(5)

    assert new_token is not None
    assert lock.exists()
    assert auto_research.read_lock()["token"] == new_token
