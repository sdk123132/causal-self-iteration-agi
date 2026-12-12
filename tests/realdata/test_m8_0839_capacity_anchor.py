"""0839 capacity x median-response-anchor diagnostic contracts."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_0839_capacity_anchor_diagnostic as diag  # noqa: E402
import m8_0839_independent_recompute as adjudicator  # noqa: E402


def sample_rows(seed=1, n=4, valid=9):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 12, 4), dtype=np.float64)
    x[:, :valid, 0] = rng.uniform(-0.9, 0.9, (n, valid))
    x[:, :valid, 1] = rng.normal(size=(n, valid))
    x[:, 4:valid, 2] = 1.0
    x[:, :valid, 3] = 1.0
    return x


def test_legacy_weights_have_exact_forward_parity():
    parity = diag.legacy_parity_check()
    assert parity == {"exact": True, "family_max_abs": 0.0, "abstain_max_abs": 0.0,
                      "response_max_abs": 0.0, "parameter_count": 5687}


@pytest.mark.parametrize("arm,expected", [("BASE", 5687), ("ANCHOR", 5687),
                                          ("WIDE", 29767), ("WIDE_ANCHOR", 29767)])
def test_arm_configuration_survives_save_reload(tmp_path, arm, expected):
    diag.configure_arm(arm)
    model = diag.RawSequenceFamilyModel(seed=7)
    assert sum(int(value.size) for value in model.params().values()) == expected
    x = sample_rows(seed=8, n=3)
    model.set_standardization(x)
    model.w_point1 += 0.125
    before = model.predict_family(x)[0], model.predict_family(x)[1], model.predict_response(x, diag.gate.Q)
    before_digest = model.digest()
    path = tmp_path / f"{arm}.json"
    model.save_json(path)
    del model
    diag.configure_arm("WIDE_ANCHOR" if arm == "BASE" else "BASE")
    restored = diag.RawSequenceFamilyModel.from_json(path)
    assert (diag.POINT_HIDDEN, diag.HEAD_HIDDEN, diag.MEDIAN_CENTER) == diag.ARMS[arm]
    after = restored.predict_family(x)[0], restored.predict_family(x)[1], restored.predict_response(x, diag.gate.Q)
    for expected_array, actual_array in zip(before, after):
        assert np.array_equal(expected_array, actual_array)
    assert restored.digest() == before_digest


@pytest.mark.parametrize("arm", diag.ARMS)
def test_valid_record_permutation_preserves_all_heads(arm):
    diag.configure_arm(arm)
    model = diag.RawSequenceFamilyModel(seed=19)
    for valid in (6, 9):
        x = sample_rows(seed=20 + valid, n=3, valid=valid)
        model.set_standardization(x)
        family, abstain = model.predict_family(x)
        response = model.predict_response(x, diag.gate.Q)
        order = np.random.default_rng(100 + valid).permutation(valid)
        changed = x.copy()
        changed[:, :valid] = x[:, order]
        actual_family, actual_abstain = model.predict_family(changed)
        actual_response = model.predict_response(changed, diag.gate.Q)
        np.testing.assert_allclose(actual_family, family, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(actual_abstain, abstain, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(actual_response, response, rtol=2e-12, atol=2e-12)


def test_live_model_configuration_and_digest_do_not_follow_global_arm():
    diag.configure_arm("WIDE_ANCHOR")
    model = diag.RawSequenceFamilyModel(seed=21)
    x6 = sample_rows(seed=22, n=3)
    x0 = x6.copy()
    x0[:, 6:] = 0.0
    model.set_standardization(x6)
    before = model.predict_response(x6, diag.gate.Q)
    digest = model.digest()
    diag.configure_arm("BASE")
    assert np.array_equal(model.predict_response(x6, diag.gate.Q), before)
    assert model.digest() == digest
    _loss, _parts, grads = model._loss_and_gradients(
        x6, np.array([0, 1, 2]), np.random.default_rng(23).normal(size=(3, 5)), x0, np.ones(5))
    assert all(np.all(np.isfinite(value)) for value in grads.values())


def test_arm_exception_writes_technical_artifact(tmp_path, monkeypatch):
    def fail(_output, _weights, _arm):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(diag, "run", fail)
    output = tmp_path / "failure.json"
    weights = tmp_path / "weights.json"
    monkeypatch.setattr(sys, "argv", ["diag", "--arm", "BASE", "--output", str(output),
                                      "--weights-output", str(weights)])
    with pytest.raises(RuntimeError, match="synthetic failure"):
        diag.main()
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["technical_failure"] == {"type": "RuntimeError", "message": "synthetic failure"}
    assert payload["selection_candidate"] is False
    assert payload["final_evaluated"] is False


def test_technical_failure_cannot_be_misreported_as_scientific_selection_or_failure():
    failed, selected, verdict = adjudicator.adjudicate(["BASE:technical_checks"], [], ["BASE"])
    assert failed and selected is None and verdict is None
    failed, selected, verdict = adjudicator.adjudicate([], ["BASE:sample_keys"], ["BASE"])
    assert failed and selected is None and verdict is None
    assert adjudicator.adjudicate([], [], []) == (False, None, "C1_CAPACITY_ANCHOR_DIAGNOSTIC_FAIL")
    assert adjudicator.adjudicate([], [], ["ANCHOR", "BASE"]) == (
        False, "BASE", "C1_CAPACITY_ANCHOR_SELECTION_PASS_SCOPED")


def test_median_anchor_ignores_padding_and_zero_head_is_flat():
    diag.configure_arm("ANCHOR")
    x = sample_rows(seed=10, n=2)
    model = diag.RawSequenceFamilyModel(seed=11)
    model.set_standardization(x)
    model.w_out[:] = 0.0
    model.b_out[:] = 0.0
    expected = np.median(x[:, :9, 1], axis=1)
    prediction = model.predict_response(x, diag.gate.Q)
    assert np.array_equal(prediction, np.repeat(expected[:, None], len(diag.gate.Q), axis=1))
    changed = x.copy()
    changed[:, 9:, :2] = 1e100
    assert np.array_equal(model.predict_response(changed, diag.gate.Q), prediction)


def test_legacy_center_zero_head_remains_global_mean():
    diag.configure_arm("BASE")
    x = sample_rows(seed=12, n=2)
    model = diag.RawSequenceFamilyModel(seed=13)
    model.set_standardization(x)
    model.w_out[:] = 0.0
    model.b_out[:] = 0.0
    prediction = model.predict_response(x, diag.gate.Q)
    assert np.array_equal(prediction, np.full((2, len(diag.gate.Q)), model.y_mean))


@pytest.mark.parametrize("median_center", [False, True])
def test_response_anchor_gradients_match_finite_differences(median_center):
    diag.configure_arm("ANCHOR" if median_center else "BASE")
    x6 = sample_rows(seed=8301, n=3)
    x0 = x6.copy()
    x0[:, 6:, :] = 0.0
    labels = np.array([0, 1, 2])
    targets = np.random.default_rng(8302).normal(size=(3, len(diag.Q_TRAIN)))
    model = diag.RawSequenceFamilyModel(seed=83)
    model.set_standardization(x6)
    weights = np.ones(5)

    def loss():
        return model._loss_and_gradients(x6, labels, targets, x0, weights)[0]

    _loss, _parts, grads = model._loss_and_gradients(x6, labels, targets, x0, weights)
    checks = [("w_point1", (0, 0)), ("w_point2", (0, 0)),
              ("w_family", (0, 0)), ("w_query", (0, 0)), ("w_out", (0, 0))]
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
        assert float(grads[name][index]) == pytest.approx(numeric, rel=1e-6, abs=1e-8), name


def test_selection_gate_uses_all_original_metrics_and_bump_oracle():
    rows = []
    for task in range(10):
        for variable in range(2):
            for family in diag.FAMS:
                p = [0.5 if name == family else 0.125 for name in diag.FAMS]
                rows.append({"seed": 1, "task_key": str(task), "var": variable, "true": family,
                             "p": p, "abstain0": 1.0, "abstain6": 0.0})
    metrics = diag.classification_metrics(rows, nmse=0.5)
    # Every task has ten rows in this synthetic metric fixture; only pooled gates are under test.
    assert metrics["per_var_acc"] == 1.0
    assert metrics["joint_acc"] == 1.0
    metrics["joint_acc"] = 0.9
    oracle = {"per_var_acc": 0.9, "recall": {family: 0.75 for family in diag.FAMS}}
    parity = {"exact": True, "parameter_count": 5687}
    assert all(diag.selection_checks(metrics, oracle, parity, True, True).values())
    for key, value in (("joint_acc", 0.95), ("brier_mean", 0.71), ("entropy_mean", 0.19),
                       ("abstain0_correct", 0.94), ("abstain6_false", 0.06), ("nmse", 0.51)):
        changed = dict(metrics)
        changed[key] = value
        assert not all(diag.selection_checks(changed, oracle, parity, True, True).values()), key
    bad_oracle = {"per_var_acc": 0.9, "recall": {**oracle["recall"], "bump": 0.74}}
    assert not all(diag.selection_checks(metrics, bad_oracle, parity, True, True).values())


def test_fresh_split_record_counts_and_no_final_interface():
    assert diag.TRAIN_SEEDS == (951001, 951002, 951003)
    assert diag.DEV_SEEDS == (951004, 951005)
    assert not hasattr(diag, "FINAL_SEEDS")
    data = diag.build_split((951001,), 40, include_oracle=True)
    assert np.array_equal(data["query_targets"], data["x6"][:, 4:9, 1])
    assert np.all(data["x6"][:, :9, 3].sum(axis=1) == 9)
    assert np.all(data["x0"][:, :6, 3].sum(axis=1) == 6)
    assert np.array_equal(data["oracle6"][:, :, [0, 2, 3]], data["x6"][:, :, [0, 2, 3]])
    assert data["generated_tasks"] == data["evaluated_tasks"] + data["excluded_flat_tasks"]
    assert all(int(n) > 0 for n in data["family_counts"])
