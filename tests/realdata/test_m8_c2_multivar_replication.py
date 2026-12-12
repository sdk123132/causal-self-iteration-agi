"""0763 独立复现协议的轻量契约测试。"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_c2_multivar_replication as r
import m8_c2_multivar_v2 as v2


def test_new_seeds_disjoint_from_original():
    assert set(r.SEEDS).isdisjoint(set(v2.SEEDS))
    assert len(r.SEEDS) == 5


def test_replication_uses_same_protocol_constants():
    assert v2.N_TASK == 60
    assert v2.N_INIT == 6
    assert v2.N_QUERY == 6
    assert v2.JOINT_THRESH == 0.70


def test_verdict_priority_shape():
    assert hasattr(r, "build_payload")
    assert set(r.ARMS) == {"active", "fixed", "random"}
