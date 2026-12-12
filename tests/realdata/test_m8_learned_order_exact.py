"""0810 经验排序精确四关的契约测试；不跑完整80任务。"""
from __future__ import annotations

import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_learned_order_exact.py"
SPEC = importlib.util.spec_from_file_location("m8_learned_order_exact", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_history_source_and_training_frozen():
    training = mod.train_from_history()
    assert training["n_history_tasks"] == 104
    assert training["n_eligible"] == 100
    assert training["outcomes"] == {"POSITIVE": 72, "NEGATIVE": 28}
    assert training["selected_max"]["tau_exact"] == "7/8"
    assert training["max_support_ok"] is True
    assert training["pure_tau_exact"] == "2/1"
    assert training["pure_support_ok"] is True
    assert training["pure_switch_a_values"] == [2, 3]
    assert len(training["samples"]) == 100


def test_test_grid_80_and_new_a_values():
    tasks = mod.build_tasks()
    assert len(tasks) == 80
    counts = {}
    for t in tasks:
        counts[t["family"]] = counts.get(t["family"], 0) + 1
        assert t["a"] in (4, 5, 6, 7)
        assert t["a"] not in (1, 2, 3)
    assert counts == {"quadratic_a4": 24, "quadratic_a5": 24,
                      "affine_A6": 16, "affine_A7": 16}


def test_q_formula_and_no_truth_needed():
    training = mod.train_from_history()
    for sample in training["samples"]:
        assert Fraction(sample["q_exact"]) > 0
    # 新任务q由两点证据唯一决定；同几何不同kind在此网格不是成对出现，
    # 因此只检验公式与切换阈值，不声称解决了观测等价。
    assert mod.switched(Fraction(2), Fraction("2"))
    assert not mod.switched(Fraction(1), Fraction("2"))
    assert mod.switched(Fraction(4), Fraction("7/8"))


def test_preflight_matches_frozen_file():
    path = ROOT / "results" / "0810_preflight_switch_plan.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    training = mod.train_from_history()
    tasks = mod.build_tasks()
    # 不调用真实四关，直接由spec计算证据q，与preflight逐任务核对。
    for row, spec in zip(saved["tasks"], tasks):
        hx, cx = spec["hx"], spec["cx"]
        hy = mod.base.truth_y(spec, hx)
        cy = mod.base.truth_y(spec, cx)
        q = Fraction(cy-hy, cx*cx-hx*hx)
        assert row["task_id"] == spec["task_id"]
        assert row["q_exact"] == mod.ftext(q)
        assert row["max_switch"] == mod.switched(q, training["max_tau"])
        assert row["pure_switch"] == mod.switched(q, training["pure_tau"])
    assert saved["max_tau_exact"] == "7/8"
    assert saved["pure_tau_exact"] == "2/1"
    assert sum(r["max_switch"] for r in saved["tasks"]) == 76
    assert sum(r["pure_switch"] for r in saved["tasks"]) == 48


def test_order_for_uses_only_q_and_preserves_pool():
    class C:
        def __init__(self, cid):
            self.candidate_id = cid
    generated = [C("quadratic_fit"), C("counterexample_offset"), C("affine_fit")]
    old = mod.order_for("OLD", generated, Fraction(4), Fraction("7/8"), Fraction(2))
    assert [c.candidate_id for c in old] == [
        "counterexample_offset", "affine_fit", "quadratic_fit"]
    pure = mod.order_for("PURE", generated, Fraction(4), Fraction("7/8"), Fraction(2))
    assert pure[0].candidate_id == "quadratic_fit"
    pure_affine = mod.order_for("PURE", generated, Fraction(6, 4),
                                Fraction("7/8"), Fraction(2))
    assert pure_affine[0].candidate_id == "counterexample_offset"
    assert {c.candidate_id for c in pure} == {c.candidate_id for c in old}


def test_verdict_distinguishes_max_failure_pure_pass():
    training = {"n_eligible": 100, "max_support_ok": True, "pure_support_ok": True}
    good_conditions = {f"P{i}": True for i in range(2, 7)}
    bad_conditions = {f"P{i}": False for i in range(2, 7)}
    good = {"n_both_valid": 80, "conditions": dict(good_conditions, P2=True)}
    bad = {"n_both_valid": 80, "conditions": dict(bad_conditions, P2=True)}
    assert mod.verdict_for(training, {"MAX": bad, "PURE": good}) == \
        "MAX_ORDER_NO_GAIN_BUT_PURE_ORDER_PASS_SCOPED"
    assert mod.verdict_for(training, {"MAX": good, "PURE": good}) == \
        "LEARNED_ORDER_EXACT_GATE_PASS_SCOPED"
    assert mod.verdict_for(training, {"MAX": bad, "PURE": bad}) == "LEARNED_ORDER_NO_GAIN"
    sparse = {"n_both_valid": 80, "conditions": dict(good_conditions, P2=False)}
    assert mod.verdict_for(training, {"MAX": sparse, "PURE": good}) == \
        "MODIFIER_NOT_IDENTIFIABLE"


def test_training_payload_is_json_canonicalizable():
    training = mod.train_from_history()
    encoded = mod.canonical(training)
    decoded = json.loads(encoded)
    assert decoded["max_tau"] == "7/8"
    assert decoded["pure_tau"] == "2/1"
    assert decoded["selected_max"]["objective_exact"]
    assert len(decoded["threshold_evaluations"]) >= 10
    assert "objective" not in decoded["threshold_evaluations"][0]


def test_exact_delta_counts_and_zero_harm_requires_no_losses():
    # 纯Fraction判据反例，防止用平均正增益掩盖负任务。
    deltas = [Fraction(10), Fraction(-1)]
    assert sum(d > 0 for d in deltas) == 1
    assert sum(d < 0 for d in deltas) == 1
    assert sum(deltas) > 0 and not (sum(d < 0 for d in deltas) == 0)


def test_witness_sanity_is_expensive_but_real():
    # 单个真实四关witness，确认复用0768语义未漂移；不跑80任务。
    sanity = mod.base.run_witness_sanity()
    assert sanity["ok"] is True
    assert sanity["observed"]["OLD"] == ["affine_fit", "14/3", "76/1"]
    assert sanity["observed"]["NEW"] == ["quadratic_fit", "0/1", "0/1"]
