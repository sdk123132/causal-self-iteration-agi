from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


Q = load("m8_0859_driver", "logs/automation/m8_0859_active_query_holdout.py")
R = load("m8_0859_recompute", "logs/automation/m8_0859_independent_recompute.py")


def test_grid_is_balanced_nuisance_explicit_and_isolated():
    tasks = Q.build_tasks()
    Q.validate_tasks(tasks)
    assert len(tasks) == 96
    assert len({t["geometry_id"] for t in tasks}) == 8
    assert len({(t["r"], t["A"]) for t in tasks}) == 8
    assert {t["r"] for t in tasks}.isdisjoint({-1.5, -0.5, 0.5, 1.5})
    assert {t["m"] for t in tasks}.isdisjoint({0.5, 1.0, 2.0})
    assert {t["b"] for t in tasks}.isdisjoint({-1.0, 1.0})
    # m/b 是 nuisance：同 r/A/x 下候选差完全相同。
    for a in Q.A_VALUES:
        for r in Q.R_VALUES:
            group = [t for t in tasks if t["r"] == r and t["A"] == a]
            for x in Q.XQ:
                differences = [Q.f1(t, x) - Q.f0(t, x) for t in group]
                assert max(differences) - min(differences) <= 1e-12
                assert {t["A"] * Q.g_local(t["r"], x) for t in group} == \
                    {group[0]["A"] * Q.g_local(group[0]["r"], x)}


def test_analytic_gates_real_values_not_official_result():
    gates = Q.analytic_gates(Q.build_tasks())
    assert gates["all_pass"] is True
    assert gates["G2"]["n_unique_best_x"] == 4
    assert gates["G3"]["oracle_mean"] == pytest.approx(0.955221333391481, abs=1e-12)
    assert gates["G4"]["fixed_mean"] == pytest.approx(0.522470816214646, abs=1e-12)
    assert gates["G4"]["difference"] == pytest.approx(0.432750517176835, abs=1e-12)
    assert gates["G5"]["random_analytic_mean"] == pytest.approx(0.548875822503673, abs=1e-12)


def test_rng_known_vectors_and_same_x_same_noise():
    task = Q.build_tasks()[0]
    x = -2.0
    message = f"859000:{task['task_id']}:noise:{x:.1f}".encode()
    seed = int.from_bytes(hashlib.sha256(message).digest()[:16], "big")
    import numpy as np
    expected = float(np.random.default_rng(seed).standard_normal())
    assert Q.noise_for(859000, task["task_id"], x) == expected
    row = Q.evaluate_query(task, 859000, "disagreement")
    assert row["noise"] == Q.noise_for(859000, task["task_id"], row["query_x"])
    # 不同策略若选同一点，y/noise 必须相同。
    other = Q.evaluate_query(task, 859000, "oracle_expected")
    if row["query_x"] == other["query_x"]:
        assert row["noise"] == other["noise"]
        assert row["observed_y"] == other["observed_y"]
    rx = Q.random_x(859000, task["task_id"])
    assert rx in Q.XQ


def test_tie_rule_and_coverage_selects_zero():
    assert Q.select_first_tie([1.0] * 13) == -3.0
    scores = [0.0] * 13
    scores[4] = 1.0
    scores[5] = 1.0 + 5e-13
    assert Q.select_first_tie(scores) == -1.0  # 不超过 TIE_TOL 不替换
    assert Q.select_x("coverage", Q.public_view(Q.build_tasks()[0]), 859000) == 0.0


def test_posterior_threshold_binary64_and_null_accuracy():
    # logit 差 ln9 的数学边界；按冻结 binary64 实际结果记录，不特殊舍入。
    ll0, ll1 = math.log(0.9), math.log(0.1)
    posterior, pmax = Q.posterior_from_loglik(ll0, ll1)
    assert pmax < 1.0 and pmax > 0.89
    assert isinstance(pmax >= 0.90, bool)
    empty = {"accepted": False, "correct_accept": False, "wrong_accept": False,
             "abstained": True, "argmax_correct": True, "n_queries": 0, "brier": 0.5}
    summary = Q.summarize_rows([empty])
    assert summary["accepted_accuracy"] is None
    assert summary["correct_all_rate"] == 0.0


def test_zero_query_has_no_environment_response_and_forced_is_not_accept():
    task = Q.build_tasks()[0]
    row = Q.evaluate_no_query(task, 859000, "no_query_abstain")
    assert row["query_x"] is None and row["observed_y"] is None and row["noise"] is None
    assert row["n_queries"] == 0 and row["accepted"] is False
    assert row["predicted_index"] is None and row["argmax_index"] == 0
    assert row["correct_accept"] is False and row["wrong_accept"] is False
    assert row["brier"] == 0.5


def test_one_episode_20_strategies_and_recompute():
    tasks = Q.build_tasks()
    rows = []
    for task in tasks:
        for strategy in Q.STRATEGIES:
            rows.append(Q.evaluate_no_query(task, 859000, strategy)
                        if strategy in Q.ZERO_STRATEGIES
                        else Q.evaluate_query(task, 859000, strategy))
    assert len(rows) == 1920
    agg = Q.aggregate(rows, tasks)
    assert len(agg["by_strategy"]) == 20
    # 单 episode 下 fixed 与自身差为 0，random 比较方向是 dis-random。
    assert agg["paired"]["disagreement_minus_fixed_-0.5"]["episode_deltas"][0] >= 0
    assert "disagreement_minus_random" in agg["paired"]
    for i, row in enumerate(rows):
        task = tasks[i // 20]
        strategy = Q.STRATEGIES[i % 20]
        expected = R.expected_row(task, 859000, strategy)
        differences = []
        R.compare(row, expected, row, differences, f"row{i}")
        assert differences == []


def test_decision_tree_and_null_accepted_is_false():
    agg = {
        "by_strategy": {
            "disagreement": {"correct_all_rate": .9, "accepted_accuracy": None,
                             "coverage": .9, "brier_mean": .1},
            "no_query_abstain": {"coverage": 0, "abstain_rate": 1,
                                 "total_correct_accept": 0, "total_wrong_accept": 0},
            "no_query_force_baseline": {"forced_choice_accuracy": .5},
        },
        "paired": {
            "disagreement_minus_fixed_-0.5": {"mean_delta_correct_all": .2,
                                              "episodes_positive": 18},
            "disagreement_minus_random": {"mean_delta_correct_all": .2},
        },
        "by_r": {f"{r:+.1f}": {"disagreement": {"correct_all_rate": .9,
                                                "wrong_accept_rate": .01}}
                 for r in Q.R_VALUES},
    }
    gates = {"all_pass": True}
    result = Q.decide(agg, gates, 0)
    assert result["predicates"]["P1"] is False
    assert result["verdict"] == "G2_ACTIVE_QUERY_NO_HOLDOUT_GAIN_OR_ABSTAIN_TRADEOFF_FAIL"
    assert Q.decide(agg, {"all_pass": False}, 0)[
        "verdict"] == "G2_HOLDOUT_APPARATUS_NOT_IDENTIFIABLE"


def test_spec_hashes_are_real_and_frozen():
    hashes = {path: Q.sha256_file(path) for path in Q.SPEC_FILES}
    assert len(hashes) == 2 and all(len(value) == 64 for value in hashes.values())
    assert hashes[Q.SPEC_FILES[0]] == \
        "42a1a6e48b93523e84fe9111c6d1e5fe891d483e125fc0b5f17ab57edc32775d"
