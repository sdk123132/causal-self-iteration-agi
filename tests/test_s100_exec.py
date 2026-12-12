from __future__ import annotations

import importlib.util
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "s100_exec", ROOT / "scripts" / "s100_exec.py"
)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(module)


def _info(name: str) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = 0
    return info


def test_sync_filter_excludes_state_locks_and_caches() -> None:
    assert module._archive_filter(_info("src/causal_rsi/modify/loop.py")) is not None
    assert module._archive_filter(_info("src/__pycache__/loop.pyc")) is None
    assert module._archive_filter(_info("logs/automation/round.lock")) is None
    assert module._archive_filter(_info("logs/automation/round.guard")) is None
    assert module._archive_filter(_info("auto-state.json")) is None
    assert module._archive_filter(_info("AUTOWORK.md")) is None


def test_safe_member_rejects_traversal_and_absolute_paths() -> None:
    assert module._safe_member("results/run1.json")
    assert module._safe_member("logs/automation/remote_thermal/run.jsonl")
    assert not module._safe_member("../outside.json")
    assert not module._safe_member("/etc/passwd")
    assert not module._safe_member("src/causal_rsi/modify/loop.py")


def test_remote_config_uses_s100_defaults() -> None:
    remote = module.load_remote()
    assert remote["host"] == "192.168.214.9"
    assert remote["user"] == "sunrise"
    assert remote["workspace"] == "/home/sunrise/13_因果自迭代AGI"
