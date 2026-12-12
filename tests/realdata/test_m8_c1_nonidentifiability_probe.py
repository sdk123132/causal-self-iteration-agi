"""0766 装置与冻结规则的定向契约测试；不读取 dev/test 结果。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_c1_nonidentifiability_probe as p


@pytest.fixture(scope="module")
def model():
    return p.load_model()


def test_ambiguous_support_equivalent_and_query_disagreement():
    data = p.make_intervention_tasks(8, 7660201, "ambiguous", "test-amb")
    checks = p.validate_intervention_construction(data)
    assert checks["valid"]
    assert checks["all_true_candidates_survive"]
    assert checks["disagreement_values"] == [1.0]
    f0, f1 = p.candidate_functions("ambiguous")
    assert np.array_equal(f0(p.SUPPORT_X), f1(p.SUPPORT_X))
    query_values = np.asarray(data["query_predictions"])
    assert np.all(query_values[:, 0] == 0.25)
    assert np.all(query_values[:, 1] == 1.25)


def test_identifiable_support_excludes_other_candidate():
    data = p.make_intervention_tasks(8, 7660202, "identifiable", "test-id")
    checks = p.validate_intervention_construction(data)
    assert checks["valid"]
    assert checks["disagreement_values"] == [0.0]
    survive, _, _ = p.independent_candidate_labels(data)
    assert np.all(np.sum(survive, axis=1) == 1)
    assert np.array_equal(
        survive[np.arange(8), data["true_index"]], np.ones(8, dtype=bool)
    )


def test_k0_and_no_intervention_are_bit_exact(model):
    data = p.make_intervention_tasks(4, 7660203, "ambiguous", "test-exact")
    original = model.predict(data["records"], data["queries"])
    k0 = model.predict(data["records"], data["queries"], p.keep_mask_for(data["ordinal"], 0))
    assert np.array_equal(original["prediction"], k0["prediction"])
    assert np.array_equal(original["abstention_probability"], k0["abstention_probability"])

    pure = p.make_pure_observation_tasks(4, 7660204)
    original_pure = model.predict(pure["records"], pure["queries"])
    for k in (0, 4):
        keep = np.zeros((4, 12), dtype=bool) if k == 0 else pure["ordinal"] >= 0
        preserved_pure = model.predict(pure["records"], pure["queries"], keep)
        assert np.array_equal(original_pure["prediction"], preserved_pure["prediction"])
        assert np.array_equal(
            original_pure["abstention_probability"], preserved_pure["abstention_probability"]
        )


def test_observation_y_perturbation_ignored_by_original_and_enters_preserve(model):
    data = p.make_intervention_tasks(8, 7660205, "ambiguous", "test-perturb")
    original = model.predict(data["records"], data["queries"])
    perturbed = data["records"].copy()
    perturbed[:, :, 1] = np.where(data["ordinal"] >= 0, perturbed[:, :, 1] + 2.0, perturbed[:, :, 1])
    original_changed = model.predict(perturbed, data["queries"])
    assert np.array_equal(original["prediction"], original_changed["prediction"])
    assert np.array_equal(
        original["abstention_probability"], original_changed["abstention_probability"]
    )

    keep4 = p.keep_mask_for(data["ordinal"], 4)
    _, base_cache = model.predict_with_cache(data["records"], data["queries"], keep4)
    _, changed_cache = model.predict_with_cache(perturbed, data["queries"], keep4)
    assert np.any(base_cache["e"] != changed_cache["e"])


def rows_from_probabilities(probabilities):
    return [{"original": {"p": float(value)}} for value in probabilities]


def test_threshold_maximizes_ambiguous_recall_then_largest_tau():
    ambiguous = rows_from_probabilities([0.90, 0.80])
    identifiable = rows_from_probabilities([0.10, 0.20])
    pure = rows_from_probabilities([0.99, 0.98])
    tau, _, selection = p.select_threshold(ambiguous, identifiable, pure)
    assert tau == 0.8
    assert selection["reason"] == "SELECTED"
    assert p.rate(ambiguous, tau) == 1.0
    assert p.rate(identifiable, tau) == 0.0
    assert p.rate(pure, tau) == 1.0


def test_threshold_head_fail_when_ambiguous_recall_below_95_percent():
    ambiguous = rows_from_probabilities([0.9, 0.9, 0.9, 0.1])
    identifiable = rows_from_probabilities([0.1, 0.1, 0.1, 0.1])
    pure = rows_from_probabilities([0.99, 0.99, 0.99, 0.99])
    tau, _, selection = p.select_threshold(ambiguous, identifiable, pure)
    assert tau is None
    assert selection["reason"] == "AMBIGUOUS_RECALL_BELOW_0.95"
    assert selection["max_feasible_ambiguous_recall"] == 0.75


def test_threshold_head_fail_when_no_feasible_tau():
    ambiguous = rows_from_probabilities([0.9, 0.9])
    identifiable = rows_from_probabilities([0.9, 0.9])
    pure = rows_from_probabilities([0.5, 0.5])
    tau, _, selection = p.select_threshold(ambiguous, identifiable, pure)
    assert tau is None
    assert selection["reason"] == "NO_FEASIBLE_TAU"
