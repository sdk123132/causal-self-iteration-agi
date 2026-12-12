"""0807 局部诊断候选束的契约与判据测试。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "logs" / "automation" / "m8_local_diagnostic_query.py"
SPEC = importlib.util.spec_from_file_location("m8_local_diagnostic_query", PATH)
mod = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(mod)


def test_grid_96_balanced_and_stable():
    tasks = mod.build_tasks()
    assert len(tasks) == 96
    assert len({t["task_id"] for t in tasks}) == 96
    for r in mod.ROOTS:
        rows = [t for t in tasks if t["r"] == r]
        assert len(rows) == 24
        assert sum(t["kind"] == "baseline" for t in rows) == 12
        assert sum(t["kind"] == "local" for t in rows) == 12
    assert [t["task_id"] for t in tasks] == [t["task_id"] for t in mod.build_tasks()]


def test_initial_evidence_exact_and_nonzero_query_difference():
    for t in mod.build_tasks():
        values = mod.candidate_values(t)
        assert abs(values["h"] - (t["m"] * mod.H + t["b"])) <= 1e-12
        assert abs(values["c"] - (t["m"] * mod.C + t["b"])) <= 1e-12
        assert abs(values["h"] - mod.truth(t, -4.0)) <= 1e-12
        assert abs(values["c"] - mod.truth(t, 4.0)) <= 1e-12
        d = np.asarray(values["f1_x"]) - np.asarray(values["f0_x"])
        assert np.all(np.isfinite(d))
        assert np.any(np.abs(d) > 1.0)


def test_strategy_view_hides_kind_and_truth():
    t = mod.build_tasks()[0]
    view = mod.public_view(t)
    assert "kind" not in view and "true_index" not in view
    assert "truth" not in view
    assert "candidates" in view
    assert mod.truth(t, 0.0) in (mod.candidate_values(t)["f0_at_0"],
                                 mod.candidate_values(t)["f1_at_0"])
    # 同几何的 baseline/local 必须不可由策略视图区分。
    assert mod.public_view(t) == mod.public_view(mod.build_tasks()[1])


def test_noise_deterministic_and_cross_strategy():
    a = mod.noise(807000, "task_000", 0.5)
    b = mod.noise(807000, "task_000", 0.5)
    assert a == b and isinstance(a, float)
    assert a != mod.noise(807001, "task_000", 0.5)


def test_posterior_map_and_tie():
    p = mod.posterior(np.array([0.0, 2.0]), 0.0, 0.0)
    assert p[0] > p[1]
    tie = mod.posterior(np.array([0.0, 0.0]), 1.0, 1.0)
    assert np.allclose(tie, [0.5, 0.5])
    assert mod.predict_index(np.array([0.0, 0.0]), 1.0, 1.0) == 0


def test_expected_correct_formula_bounds_and_monotone():
    assert mod.expected_correct(0.0) == 0.5
    assert mod.expected_correct(10.0) > mod.expected_correct(2.0)
    assert mod.expected_correct(10.0) <= 1.0


def test_analytic_gate_structure_and_no_episodes_on_fail(monkeypatch):
    tasks = mod.build_tasks()
    gate = mod.analytic_gate(tasks)
    assert gate["n_tasks"] == 96
    assert len(gate["fixed_expected"]) == len(mod.XQ)
    assert gate["strongest_fixed"] in mod.XQ
    assert gate["oracle_mean"] >= gate["global_mean"]
    assert gate["passes"] == all(gate["conditions"].values())
    assert set(gate["conditions"]) == {"G1_local_best", "G2_positions", "G3_oracle",
                                       "G4_gap", "G5_random"}
    # 强制失败时，run 必须在噪声 episode 前返回；若调用 episode 生成则测试报错。
    monkeypatch.setattr(mod, "run_episodes", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("episodes must not run")))
    bad = dict(gate)
    bad["passes"] = False
    monkeypatch.setattr(mod, "analytic_gate", lambda tasks: bad)
    payload = mod.build_payload(run_episodes_if_gate_passes=True)
    assert payload["verdict"] == "ADAPTIVE_QUERY_LOCAL_BUNDLE_NOT_IDENTIFIABLE"
    assert payload.get("rows", []) == []


def test_choice_rules_and_rel_equals_disagreement():
    t = mod.public_view(mod.build_tasks()[0])
    rng = np.random.default_rng(1)
    d = mod.disagreement_point(t)
    assert d in mod.XQ
    assert mod.choose("reliability_known", t, rng) == mod.choose("disagreement", t, rng)
    assert mod.choose("coverage", t, rng) in mod.XQ
    assert mod.choose("fixed_0.5", t, rng) == 0.5
    assert mod.choose("oracle_expected", t, rng) in mod.XQ


def test_verdict_tree_requires_all_conditions():
    base = {f"P{i}": True for i in range(1, 8)}
    assert mod.verdict_from_conditions(base) == "ADAPTIVE_LOCAL_DIAGNOSTIC_PASS_SCOPED"
    broken = dict(base)
    broken["P2"] = False
    assert mod.verdict_from_conditions(broken) == "ADAPTIVE_QUERY_NO_GAIN_OVER_STRONG_FIXED"


def test_v2_global_fixed_tie_uses_xq_order():
    tasks = mod.build_tasks()
    gate = mod.analytic_gate(tasks)
    assert gate["strongest_fixed"] == -0.5
    assert abs(gate["fixed_expected"]["-0.5"] - gate["fixed_expected"]["0.5"]) <= 1e-12
    assert any(set(pair) == {3, 5} for pair in gate["fixed_ties"])
    # 严格大于 TIE_TOL 才替换，不能因最后浮点位翻转到 +0.5。
    scores = [0.0] * len(mod.XQ)
    scores[1] = 1e-13
    assert mod.select_first_tie(scores)[0] == -1.8
    scores[1] = 2e-12
    assert mod.select_first_tie(scores)[0] == -1.5


def test_v2_random_rng_uses_internal_task_id():
    import hashlib
    seed = int.from_bytes(hashlib.sha256(b"807000:task_000").digest()[:16], "big")
    expected = mod.XQ[int(np.random.default_rng(seed).integers(9))]
    rng = mod.random_rng(807000, "task_000")
    view = mod.public_view(mod.build_tasks()[0])
    assert mod.choose("random", view, rng) == expected
    try:
        mod.choose("random", view, None)
    except mod.LocalBundleApparatusError:
        pass
    else:
        raise AssertionError("random without task-seeded rng must fail")


def test_v2_apparatus_and_all_rel_disagreement_choices():
    tasks = mod.build_tasks()
    report = mod.validate_apparatus(tasks)
    assert report["n_tasks"] == 96 and report["n_pairs"] == 48
    for t in tasks:
        view = mod.public_view(t)
        assert mod.choose("reliability_known", view, None) == mod.choose(
            "disagreement", view, None)


def test_v2_cross_strategy_same_point_has_same_noise():
    tasks = mod.build_tasks()[:2]
    gate = mod.analytic_gate(mod.build_tasks())
    rows = mod.run_episodes(tasks, gate)
    index = {(r["strategy"], r["episode_seed"], r["task_id"]): r for r in rows}
    for episode in mod.EPISODE_SEEDS:
        for t in tasks:
            for a, b in (("reliability_known", "disagreement"),
                         ("fixed_-0.5", "strongest_fixed_analytic")):
                ra, rb = index[a, episode, t["task_id"]], index[b, episode, t["task_id"]]
                assert ra["query_x"] == rb["query_x"]
                assert ra["noise"] == rb["noise"]
                assert ra["observed_y"] == rb["observed_y"]


def _quality_summary(rel_acc=0.95, fixed_acc=0.60, brier=0.08,
                     rel_by_r=None, fixed_by_r=None):
    roots = [str(x) for x in mod.ROOTS]
    rel_by_r = rel_by_r or {r: rel_acc for r in roots}
    fixed_by_r = fixed_by_r or {r: fixed_acc for r in roots}
    def arm(acc, by_r, brier_value):
        return {"accuracy": acc, "brier": brier_value,
                "by_r": {r: {"accuracy": by_r[r]} for r in roots}}
    episodes = [0.35] * 20
    paired = {"mean": 0.35, "positive_episodes": 20, "per_episode": episodes}
    return {"by_strategy": {
                "reliability_known": arm(rel_acc, rel_by_r, brier),
                "strongest_fixed_analytic": arm(fixed_acc, fixed_by_r, 0.4),
                "random": arm(0.6, fixed_by_r, 0.4)},
            "paired": {"strongest_fixed_analytic": paired,
                       "random": paired}}


def test_v2_p5_p6_behavior_counterexamples():
    tasks = mod.build_tasks()
    good, _ = mod.quality_conditions(tasks, _quality_summary())
    assert good["P5"] and good["P6"]
    harmful = _quality_summary(rel_by_r={"-1.5": 0.70, "-0.5": 0.95,
                                         "0.5": 0.95, "1.5": 0.95})
    bad_p5, readings = mod.quality_conditions(tasks, harmful)
    assert not bad_p5["P5"] and not readings["P5_by_r"]["-1.5"]
    noisy = _quality_summary(brier=0.21)
    bad_p6, _ = mod.quality_conditions(tasks, noisy)
    assert not bad_p6["P6"]
