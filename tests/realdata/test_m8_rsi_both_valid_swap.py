"""0768 双方合格后代交换装置的轻量定向契约。"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_rsi_both_valid_swap as r


def test_frozen_grid_counts_and_no_holdout_leak():
    tasks = r.build_tasks()
    assert len(tasks) == 104
    assert Counter(row["kind"] for row in tasks) == {"quadratic": 72, "affine": 32}
    assert len({row["task_id"] for row in tasks}) == 104
    for row in tasks:
        assert {row["hx"], row["cx"], r.PROBE_X}.isdisjoint(r.HOLDOUT_X)
        assert row["hx"] != row["cx"]
        assert row["cx"] not in (row["hx"], -row["hx"])
        assert row["m"] in (1, 2)


def test_witness_fraction_arithmetic():
    old_errors = [Fraction(-6), Fraction(2), Fraction(-6)]
    assert sum(abs(e) for e in old_errors) / 3 == r.Fraction(14, 3)
    assert sum(e * e for e in old_errors) == 76
    assert sum(e * e for e in [Fraction(0), Fraction(0), Fraction(0)]) == 0


def test_execute_witness_is_pure_json_and_abl_equals_old():
    spec = {
        "task_id": "witness-test", "family": "quadratic_a2", "kind": "quadratic",
        "a": 2, "c": 1, "hx": 1, "cx": 3, "m": 1, "b": 2,
    }
    row = r.execute_task(spec, r.WITNESS_X)
    payload = json.loads(r.canonical_bytes({"row": row}))
    assert payload["row"]["same_initial_artifact"] is True
    assert payload["row"]["ablation_equals_old"] is True
    old, new = row["arms"]["OLD"], row["arms"]["NEW"]
    assert old["selected_candidate_id"] == "affine_fit"
    assert new["selected_candidate_id"] == "quadratic_fit"
    assert old["mae"]["exact"] == "14/3"
    assert old["sse"]["exact"] == "76/1"
    assert new["mae"]["exact"] == "0/1"
    assert new["sse"]["exact"] == "0/1"
    assert old["valid_count"] >= 1 and new["valid_count"] >= 1
    assert all(len(c["gates"]) == 4 for c in old["candidates"] + new["candidates"])


def test_negative_controls_and_independent_witness_recalc():
    sanity = r.run_witness_sanity()
    assert sanity["ok"] is True
    assert sanity["mutation_passed"] is False
    assert sanity["tiny_budget_any_valid"] is False
    assert sanity["observed"] == {
        "OLD": ["affine_fit", "14/3", "76/1"],
        "NEW": ["quadratic_fit", "0/1", "0/1"],
    }


def test_external_exact_evaluator_does_not_use_production_predict():
    body = {
        "type": "op", "op": "add",
        "args": [
            {"type": "op", "op": "mul", "args": [
                {"type": "lit", "value": 2},
                {"type": "op", "op": "mul", "args": [
                    {"type": "var", "name": "x"}, {"type": "var", "name": "x"},
                ]},
            ]},
            {"type": "lit", "value": 1},
        ],
    }
    assert [r.external_eval(body, x) for x in (0, 2, 4)] == [1, 9, 33]
