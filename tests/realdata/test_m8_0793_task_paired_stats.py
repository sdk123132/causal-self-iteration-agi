"""0793 事后配对统计的对齐与方向契约。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_0793_task_paired_stats.py"
SPEC = importlib.util.spec_from_file_location("m8_0793_task_paired_stats", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def task(index, hit, brier):
    return {"task_index": index, "rows": [{"b": 3, "joint_hit": 99, "hits": [99, 99],
                                           "brier_mean": 99},
                                          {"b": 6, "joint_hit": hit, "hits": [hit, 1 - hit],
                                           "brier_mean": brier}]}


def block(rows):
    return {"tasks": rows}


def test_task_rows_select_budget_and_align_indices():
    a = block([task(2, 1, 0.2), task(1, 0, 0.4)])
    rows = mod.task_rows({"active": a}, "active")
    assert set(rows) == {1, 2}
    assert rows[1]["joint_hit"] == 0


def test_benefit_direction_is_positive_for_improvement():
    good = task(0, 1, 0.2)
    bad = task(0, 0, 0.6)
    good_row = good["rows"][1]
    bad_row = bad["rows"][1]
    bad_row["hits"] = [0, 0]
    assert mod.benefit(good_row, bad_row, "joint_acc") == 1.0
    assert mod.benefit(good_row, bad_row, "per_var_acc") == 0.5
    assert mod.benefit(good_row, bad_row, "brier_improvement") == pytest.approx(0.4)


def test_real_input_has_five_seeds_and_sixty_paired_tasks():
    data = __import__("json").loads(mod.INPUT.read_text(encoding="utf-8"))
    values = mod.paired_values(data, "known_both", "fixed", "joint_acc")
    assert len(values) == 5
    assert all(len(v) == 60 for v in values)
    assert sum(v.sum() for v in values) == 22  # 0.073333*300
