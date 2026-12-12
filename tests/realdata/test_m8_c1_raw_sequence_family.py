"""0833 原始记录序列编码器契约测试。"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_c1_raw_sequence_family as raw  # noqa: E402
import m8_0833_independent_recompute as independent  # noqa: E402
import m8_c2_multivar_neural_gate as gate  # noqa: E402


def test_sequence_layout_preserves_valid_mask_and_flags():
    task = gate.make_task(941001, 0)
    states = gate.initial_records(task)
    x0 = raw.sequence_array(states[0])
    assert x0.shape == (12, 4)
    assert np.all(x0[:6, 3] == 1.0)
    assert np.all(x0[6:, :] == 0.0)
    assert np.all(x0[:4, 2] == 0.0)
    assert np.all(x0[4:6, 2] == 1.0)
    for step in range(1, 7):
        i, x = gate.fixed_choice(step, states)
        states[i].add_intervention(x, gate.query_environment(task, i, x))
    x6 = raw.sequence_array(states[0])
    assert np.all(x6[:9, 3] == 1.0)
    assert np.all(x6[9:, :] == 0.0)
    assert np.all(x6[4:9, 2] == 1.0)


def test_model_outputs_are_normalized_finite_and_reject_empty():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 12, 4))
    x[:, :, 2] = (rng.random((3, 12)) > 0.5).astype(float)
    x[:, :, 3] = 1.0
    model = raw.RawSequenceFamilyModel(seed=7)
    model.set_standardization(x)
    p, abstain = model.predict_family(x)
    assert p.shape == (3, 5)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all((abstain >= 0.0) & (abstain <= 1.0))
    response = model.predict_response(x, np.linspace(-1, 1, 5))
    assert response.shape == (3, 5)
    assert np.all(np.isfinite(response))
    with pytest.raises(ValueError, match="at least one valid"):
        model.predict_family(np.zeros((1, 12, 4)))


def test_save_load_is_exact_after_parameter_change(tmp_path):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2, 12, 4))
    x[:, :, 2] = 1.0
    x[:, :, 3] = 1.0
    model = raw.RawSequenceFamilyModel(seed=11)
    model.set_standardization(x)
    model.w_point1 += 0.125
    model.b_family += 0.25
    q = np.linspace(-0.5, 0.5, 3)
    before_p, before_a = model.predict_family(x)
    before_r = model.predict_response(x, q)
    path = tmp_path / "weights.json"
    model.save_json(path)
    del model
    restored = raw.RawSequenceFamilyModel.from_json(path)
    after_p, after_a = restored.predict_family(x)
    after_r = restored.predict_response(x, q)
    assert np.array_equal(before_p, after_p)
    assert np.array_equal(before_a, after_a)
    assert np.array_equal(before_r, after_r)


def test_metrics_and_verdict_tree_are_explicit():
    rows = [
        {"seed": 1, "task_key": "a", "var": 0, "true": "linear", "p": [0, 1, 0, 0, 0], "abstain0": 1.0, "abstain6": 0.0},
        {"seed": 1, "task_key": "a", "var": 1, "true": "linear", "p": [0, 1, 0, 0, 0], "abstain0": 1.0, "abstain6": 0.0},
    ]
    metrics = raw.classification_metrics(rows, nmse=0.1)
    assert metrics["per_var_acc"] == 1.0
    assert metrics["joint_acc"] == 1.0
    assert metrics["abstain0_correct"] == 1.0
    assert metrics["abstain6_false"] == 0.0
    assert raw.verdict_for("dev", metrics, negative_acc=0.2, oracle_acc=0.95) == "C1_RAW_SEQUENCE_APPARATUS_FAIL"
    good = dict(metrics)
    good.update({"joint_acc": 0.5, "entropy_mean": 0.3, "min_recall": 0.4,
                 "per_seed_min_acc": 0.6, "recall": {f: 0.4 for f in raw.FAMS}})
    assert raw.verdict_for("final", good, negative_acc=0.2, oracle_acc=0.95) == "TEACHER_SUPERVISED_FAMILY_REPRESENTATION_PASS_SCOPED"
    bad_dev = {**good, "joint_acc": 0.1}
    assert raw.verdict_for("dev", bad_dev, 0.2, 0.95) == "C1_RAW_SEQUENCE_DEV_DISCRIMINABILITY_FAIL"
    assert raw.verdict_for("dev", good, negative_acc=0.2, oracle_acc=0.95,
                           zero_rejected=False) == "C1_RAW_SEQUENCE_APPARATUS_FAIL"
    assert raw.verdict_for("dev", good, negative_acc=0.2, oracle_acc=0.95,
                           reload_exact=False) == "C1_RAW_SEQUENCE_APPARATUS_FAIL"
    unstable = {**good, "per_seed_min_acc": 0.1}
    assert raw.verdict_for("final", unstable, 0.2, 0.95) == "C1_RAW_SEQUENCE_FINAL_GENERALIZATION_FAIL"
    bad_nmse = {**good, "nmse": 0.6}
    assert raw.verdict_for("final", bad_nmse, 0.2, 0.95) == "C1_RAW_SEQUENCE_CALIBRATION_OR_RECALL_FAIL"
    bad_offdiag = {**good, "max_confusion_offdiag": 0.9}
    assert raw.verdict_for("final", bad_offdiag, 0.2, 0.95) == "C1_RAW_SEQUENCE_CALIBRATION_OR_RECALL_FAIL"
    nonfinite = {**good, "brier_mean": float("nan")}
    assert raw.verdict_for("dev", nonfinite, 0.2, 0.95) == "C1_RAW_SEQUENCE_APPARATUS_FAIL"


def test_frozen_seed_partitions_do_not_overlap():
    assert not set(raw.TRAIN_SEEDS) & set(raw.DEV_SEEDS)
    assert not set(raw.TRAIN_SEEDS) & set(raw.FINAL_SEEDS)
    assert not set(raw.DEV_SEEDS) & set(raw.FINAL_SEEDS)
    assert raw.FINAL_SEEDS == (941006, 941007, 941008)


def test_permutation_seed_is_deterministic():
    a = raw.permuted_labels(np.array([0, 1, 2, 3, 4]), 933000)
    b = raw.permuted_labels(np.array([0, 1, 2, 3, 4]), 933000)
    assert np.array_equal(a, b)
    assert sorted(a.tolist()) == [0, 1, 2, 3, 4]


def test_one_training_epoch_updates_all_heads_and_stays_finite():
    rng = np.random.default_rng(4)
    n = 20
    x6 = rng.normal(size=(n, 12, 4))
    x6[:, :, 2] = (rng.random((n, 12)) > 0.5).astype(float)
    x6[:, :, 3] = 1.0
    x0 = x6.copy()
    labels = np.arange(n) % 5
    data = {"x6": x6, "x0": x0, "labels": labels,
            "query_targets": rng.normal(size=(n, len(raw.Q_TRAIN)))}
    model = raw.RawSequenceFamilyModel(seed=21)
    before = {name: value.copy() for name, value in model.params().items()}
    history = model.fit(data, epochs=1, batch_size=10, lr=0.003, seed=22)
    assert np.isfinite(history["last_loss"])
    for name in ("w_family", "b_family", "w_abstain", "b_abstain",
                 "w_query", "b_query", "w_out", "b_out"):
        assert not np.array_equal(before[name], model.params()[name]), name
    p, abstain = model.predict_family(x6[:3])
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(np.isfinite(abstain))


def test_point_encoder_gradients_match_finite_differences():
    rng = np.random.default_rng(8301)
    x6 = rng.normal(size=(3, 12, 4))
    x6[:, :, 2] = (rng.random((3, 12)) > 0.5).astype(float)
    x6[:, :, 3] = 1.0
    x0 = x6.copy()
    x0[:, 6:, :] = 0.0
    labels = np.array([0, 1, 2])
    targets = rng.normal(size=(3, len(raw.Q_TRAIN)))
    model = raw.RawSequenceFamilyModel(seed=83)
    model.set_standardization(x6)
    weights = np.ones(5)

    def loss():
        return model._loss_and_gradients(x6, labels, targets, x0, weights)[0]

    _loss, _parts, grads = model._loss_and_gradients(x6, labels, targets, x0, weights)
    checks = [("w_point1", (0, 0)), ("w_point2", (0, 0)), ("b_point1", (0,)),
              ("w_family", (0, 0)), ("w_query", (0, 0)), ("w_abstain", (0, 0))]
    eps = 1e-6
    for name, index in checks:
        parameter = getattr(model, name)
        old = float(parameter[index])
        parameter[index] = old + eps
        plus = loss()
        parameter[index] = old - eps
        minus = loss()
        parameter[index] = old
        numeric = (plus - minus) / (2 * eps)
        analytic = float(grads[name][index])
        assert analytic == pytest.approx(numeric, rel=1e-6, abs=1e-8), name


def test_invalid_rows_cannot_change_any_output():
    rng = np.random.default_rng(84)
    x = rng.normal(size=(2, 12, 4))
    x[:, :9, 3] = 1.0
    x[:, 9:, 3] = 0.0
    x[:, :, 2] = (rng.random((2, 12)) > 0.5).astype(float)
    model = raw.RawSequenceFamilyModel(seed=85)
    model.set_standardization(x)
    q = np.linspace(-0.8, 0.8, 5)
    before_p, before_a = model.predict_family(x)
    before_r = model.predict_response(x, q)
    changed = x.copy()
    changed[:, 9:, :2] = 1e100
    after_p, after_a = model.predict_family(changed)
    after_r = model.predict_response(changed, q)
    assert np.array_equal(before_p, after_p)
    assert np.array_equal(before_a, after_a)
    assert np.array_equal(before_r, after_r)


def test_split_uses_only_record_response_targets_and_closed_counts():
    data = raw.build_split((941001,), 40)
    assert np.array_equal(raw.Q_TRAIN, np.array([-0.9, 0.9, 0.0, -0.45, 0.45]))
    assert np.array_equal(data["query_targets"], data["x6"][:, 4:9, 1])
    assert data["generated_tasks"] == 40
    assert data["evaluated_tasks"] == data["n_tasks"]
    assert data["excluded_flat_tasks"] == data["n_excluded_flat"]
    assert data["generated_tasks"] == data["evaluated_tasks"] + data["excluded_flat_tasks"]
    assert len(data["seed_counts"]) == 1
    assert data["seed_counts"][0]["min_evaluated_tasks"] == 35
    assert all(int(n) > 0 for n in data["family_counts"])
    first = data["meta"][0]
    task = gate.make_task(first["seed"], first["task_index"])
    variable = first["var"]
    expected = task["functions"][variable](gate.Q) + task["offset"][variable]
    assert np.allclose(data["query_grid_targets"][0], expected, rtol=0.0, atol=1e-12)
    curves = [task["functions"][i](gate.Q) for i in range(2)]
    assert data["task_scales"][0] == pytest.approx(float(np.var(np.concatenate(curves))))
    count_keys = ("generated_tasks", "evaluated_tasks", "excluded_flat_tasks",
                  "seed_counts", "family_counts")
    expected_counts, expected_meta = independent.expected_split((941001,), 40)
    assert independent.same({k: data[k] for k in count_keys}, expected_counts)
    assert len(expected_meta) == len(data["meta"])


def test_independent_metric_recompute_matches_full_rows_exactly():
    rows = []
    for task_index in range(5):
        for variable in range(2):
            family_index = (task_index + variable) % 5
            p = np.full(5, 0.025)
            p[family_index] = 0.9
            rows.append({"seed": 941004, "task_index": task_index,
                         "task_key": f"941004:{task_index}", "var": variable,
                         "true": raw.FAMS[family_index], "p": p.tolist(),
                         "abstain0": 1.0, "abstain6": 0.0,
                         "hit": 1, "query_pred": [0.0] * 25,
                         "query_target": [0.0] * 25, "task_scale": 1.0})
    recomputed = independent.recompute_metrics(rows)
    original = raw.classification_metrics(rows, recomputed["nmse"])
    canonical_roundtrip = json.loads(json.dumps(original, sort_keys=True, allow_nan=False))
    assert independent.same(recomputed, canonical_roundtrip)


def make_recompute_payload(dev_pass):
    specs = {"train": ((941001,), 5), "dev": ((941004,), 40), "final": ((941006,), 40)}
    split_counts, metas = {}, {}
    for split, (seeds, n_tasks) in specs.items():
        split_counts[split], metas[split] = independent.expected_split(seeds, n_tasks)

    def rows_for(meta, passing):
        rows = []
        for index, row in enumerate(meta):
            true = independent.FAMS.index(row["true"])
            pred = true if passing and index % 5 else (true + 1) % 5
            p = np.full(5, 0.025)
            p[pred] = 0.9
            rows.append({**row, "p": p.tolist(), "hit": int(pred == true),
                         "abstain0": 1.0, "abstain6": 0.0,
                         "query_pred": list(row["query_target"])})
        return rows

    dev_rows = rows_for(metas["dev"], dev_pass)
    final_rows = rows_for(metas["final"], True) if dev_pass else None
    dev_metrics = independent.recompute_metrics(dev_rows)
    final_metrics = independent.recompute_metrics(final_rows) if final_rows else None
    oracle_rows = []
    for row in dev_rows:
        true = independent.FAMS.index(row["true"])
        p = [0.0] * 5
        p[true] = 1.0
        oracle_rows.append({"true": row["true"], "p": p, "hit": 1})
    dev_verdict = independent.DEV_PASS if dev_pass else independent.DEV_FAIL
    final_verdict = independent.PASS if dev_pass else dev_verdict
    return {
        "config": {"train_seeds": [941001], "n_train_tasks": 5,
                   "dev_seeds": [941004], "n_dev_tasks": 40,
                   "final_seeds": [941006], "n_final_tasks": 40},
        "response_training": {"query_points": [-0.9, 0.9, 0.0, -0.45, 0.45],
                              "target_source": "states6[variable].intervention_y",
                              "extra_training_queries": 0},
        "split_counts": split_counts, "predictions_dev": dev_rows,
        "predictions_final": final_rows, "predictions_oracle": oracle_rows,
        "dev_metrics": dev_metrics, "final_metrics": final_metrics,
        "dev_verdict": dev_verdict, "final_verdict": final_verdict,
        "negative_control": {"perm_seeds": [933000 + i for i in range(10)],
                             "accs": [0.2] * 10, "mean_acc": 0.2, "max_acc": 0.2},
        "oracle_control": {"per_var_acc": 1.0},
        "checks": {"dev": independent.core_checks(dev_metrics),
                   "final": independent.core_checks(final_metrics, final=True) if final_metrics else None,
                   "dev_metrics_finite": True,
                   "final_metrics_finite": True if final_metrics else None,
                   "negative_control_le_0.30": True, "oracle_control_ge_0.90": True,
                   "reload_exact": True, "zero_input_rejected": True},
    }


def test_independent_recompute_handles_dev_pass_and_dev_fail_branches():
    passing = independent.recompute(make_recompute_payload(True))
    assert passing["mismatches"] == []
    assert passing["final_verdict"] == independent.PASS
    failing = independent.recompute(make_recompute_payload(False))
    assert failing["mismatches"] == []
    assert failing["final_verdict"] == independent.DEV_FAIL
