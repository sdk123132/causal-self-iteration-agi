"""0822/0827/0829：q 配对不可识别装置的可失败契约。"""
from __future__ import annotations

import copy
from fractions import Fraction
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "logs" / "automation" / "m8_q_pair_nonidentifiability.py"
SPEC = importlib.util.spec_from_file_location("m8_q_pair", DRIVER)
assert SPEC.loader is not None
drv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(drv)


@pytest.fixture(scope="module")
def source():
    return drv.load_source()


@pytest.fixture(scope="module")
def first(source):
    record = source["records"][0]
    plan = source["plan_by_id"][record["task"]["task_id"]]
    context = drv.prepare_task(record, plan)
    assert context["source_mismatches"] == []
    return context


def test_q_comes_from_original_evidence_not_float_ast(source):
    records = source["records"]
    qs = [drv.q_from_initial(row["initial"]) for row in records]
    assert len(qs) == 80
    assert any(q.denominator != 1 for q in qs)
    for row, q in zip(records, qs):
        assert drv.ft(q) == row["q_exact"]
    broken = copy.deepcopy(records[0]["initial"])
    broken["evidence"][1]["observations"]["x"] = broken["evidence"][0]["observations"]["x"]
    with pytest.raises(ValueError, match="分母为零"):
        drv.q_from_initial(broken)


def test_source_body_gate_and_invariant_tampering_detected(first):
    record = first["source_record"]
    initial = drv.initial_json(first["graph"], first["evidence"], first["gaps"],
                               first["probes"], first["config"])
    reports = [drv.candidate_record(c, r, include_detail=False)
               for c, r in first["source_validation"]]
    calls = first["source_predict_calls"]
    q = first["q"]
    assert drv.compare_source_record(record, initial, reports, calls, q) == []

    bad_body = copy.deepcopy(reports)
    bad_body[0]["body"]["args"][0] = {"type": "lit", "value": 999}
    assert any("body" in item for item in drv.compare_source_record(
        record, initial, bad_body, calls, q))

    bad_gate = copy.deepcopy(reports)
    bad_gate[0]["gates"][0]["passed"] = not bad_gate[0]["gates"][0]["passed"]
    assert any("gate" in item for item in drv.compare_source_record(
        record, initial, bad_gate, calls, q))

    bad_detail = copy.deepcopy(reports)
    bad_detail[0]["invariants_detail"]["after_hash"] = "0" * 64
    assert any("invariants_detail" in item for item in drv.compare_source_record(
        record, initial, bad_detail, calls, q))


def test_world_visibility_comparison_ignores_only_scoring(first):
    q_arm = drv.run_world_arm(first, "Q", "AFFINE_FIRST")
    a_arm = drv.run_world_arm(first, "A", "AFFINE_FIRST")
    assert q_arm["sse_exact"] != a_arm["sse_exact"]
    assert drv.compare_visible_arms(q_arm, a_arm) == []
    tampered = copy.deepcopy(a_arm)
    tampered["candidates"][0]["gates"][0]["detail"]["synthetic"] = True
    assert drv.compare_visible_arms(q_arm, tampered)


def test_world_scoring_uses_selected_candidate_not_original_truth(first):
    q_arm = drv.run_world_arm(first, "Q", "QUAD_FIRST")
    a_arm = drv.run_world_arm(first, "A", "QUAD_FIRST")
    assert q_arm["selected_candidate_id"] == "quadratic_fit"
    assert a_arm["selected_candidate_id"] == "quadratic_fit"
    assert q_arm["truth_by_x"] != a_arm["truth_by_x"]
    assert q_arm["sse_exact"] == "0/1"
    assert Fraction(a_arm["sse_exact"]) > 0
    assert q_arm["candidates"] == a_arm["candidates"]


def test_no_valid_candidate_is_not_dual_zero():
    ids = ("quadratic_fit", "counterexample_offset", "affine_fit")
    candidates = {cid: {"candidate_id": cid, "passed": False} for cid in ids}
    predictions = {cid: [Fraction(0), Fraction(0), Fraction(0)] for cid in ids}
    truth_q = [Fraction(0), Fraction(0), Fraction(0)]
    truth_a = [Fraction(1), Fraction(1), Fraction(1)]
    audit = drv.action_audit(candidates, predictions, truth_q, truth_a)
    assert len(audit["permutation_rows"]) == 6
    assert all(row["selected_candidate_id"] is None for row in audit["permutation_rows"])
    assert audit["dual_zero_count"] == 0
    assert audit["dual_positive_count"] == 0


def test_mirror_requires_affine_and_quad_first_selection(first):
    assert first["source_record"]["q_exact"] == "4/1"
    q_quad = drv.run_world_arm(first, "Q", "QUAD_FIRST")
    q_affine = drv.run_world_arm(first, "Q", "AFFINE_FIRST")
    a_quad = drv.run_world_arm(first, "A", "QUAD_FIRST")
    a_affine = drv.run_world_arm(first, "A", "AFFINE_FIRST")
    assert q_quad["selected_candidate_id"] == "quadratic_fit"
    assert a_affine["selected_candidate_id"] == "affine_fit"
    d2 = drv.d2_for_context(first)
    delta_q = Fraction(q_affine["sse_exact"]) - Fraction(q_quad["sse_exact"])
    delta_a = Fraction(a_affine["sse_exact"]) - Fraction(a_quad["sse_exact"])
    assert Fraction(q_quad["sse_exact"]) == 0
    assert Fraction(a_affine["sse_exact"]) == 0
    assert Fraction(q_affine["sse_exact"]) == d2
    assert Fraction(a_quad["sse_exact"]) == d2
    assert delta_q == d2 and delta_a == -d2 and delta_q + delta_a == 0
