"""0845 frozen response-readout OLS contracts; no formal experiment execution."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_0841_capacity_anchor_diagnostic as source  # noqa: E402
import m8_0845_independent_recompute as independent  # noqa: E402
import m8_0845_response_readout_ols as diagnostic  # noqa: E402
import m8_0845_sequential_runner as runner  # noqa: E402


def arrays(model):
    return {name: value.copy() for name, value in model.params().items()}, {
        name: float(getattr(model, name)) for name in ("x_mean", "x_sd", "y_mean", "y_sd")}


def sample_rows(n=5, valid=9):
    rng = np.random.default_rng(84501)
    x = np.zeros((n, 12, 4), dtype=np.float64)
    x[:, :valid, 0] = rng.uniform(-0.9, 0.9, (n, valid))
    x[:, :valid, 1] = rng.normal(size=(n, valid))
    x[:, 4:valid, 2] = 1.0
    x[:, :valid, 3] = 1.0
    return x


def test_spec_hash_and_no_final_interface():
    assert hashlib.sha256(diagnostic.SPEC_PATH.read_bytes()).hexdigest() == diagnostic.SPEC_SHA256
    assert not hasattr(diagnostic, "FINAL_SEEDS")
    assert not hasattr(independent, "FINAL_SEEDS")


def test_ols_recovers_known_last_layer_and_query_major_layout():
    rng = np.random.default_rng(84502)
    hidden = np.tanh(rng.normal(size=(7, 5, 6)))
    w = np.arange(1, 7, dtype=np.float64).reshape(6, 1) / 10
    b = np.array([-0.125])
    target = (hidden @ w + b)[:, :, 0]
    fit = diagnostic.fit_ols(hidden, target)
    np.testing.assert_allclose(fit["w_out"], w, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(fit["b_out"], b, rtol=1e-11, atol=1e-11)
    assert fit["rank"] == 7
    assert fit["train_mse"] < 1e-25


def test_ols_rejects_rank_deficiency_and_layout_mismatch():
    with pytest.raises(ValueError, match="rank"):
        diagnostic.fit_ols(np.zeros((2, 5, 3)), np.zeros((2, 5)))
    with pytest.raises(ValueError, match="layout"):
        diagnostic.fit_ols(np.ones((2, 5, 3)), np.zeros((2, 4)))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_ols_rejects_nonfinite_hidden_and_target(bad):
    hidden = np.ones((2, 5, 3))
    target = np.zeros((2, 5))
    hidden[0, 0, 0] = bad
    with pytest.raises(ValueError, match="non-finite"):
        diagnostic.fit_ols(hidden, target)
    hidden[0, 0, 0] = 1.0
    target[0, 0] = bad
    with pytest.raises(ValueError, match="non-finite"):
        diagnostic.fit_ols(hidden, target)


def test_saved_prediction_binding_rejects_each_tamper():
    meta = [{"seed": 1, "task_index": 0, "task_key": "k", "var": "x0", "true": "D9"}]
    prediction = np.array([[1.0, 2.0]])
    target = np.array([[0.0, 1.0]])
    scale = np.array([2.0])
    original = {**meta[0], "query_pred": prediction[0].tolist(),
                "query_target": target[0].tolist(), "task_scale": float(scale[0])}
    diagnostic.verify_saved_prediction_bindings([original], meta, prediction, target, scale)
    for field in ("query_pred", "query_target", "task_scale"):
        changed = json.loads(json.dumps(original))
        if field == "task_scale":
            changed[field] += 1.0
        else:
            changed[field][0] += 1.0
        with pytest.raises(RuntimeError):
            diagnostic.verify_saved_prediction_bindings([changed], meta, prediction, target, scale)
    changed = json.loads(json.dumps(original))
    changed["task_key"] = "tampered"
    with pytest.raises(RuntimeError):
        diagnostic.verify_saved_prediction_bindings([changed], meta, prediction, target, scale)


def test_independent_summary_family_and_original_response_match_real_model_exactly():
    source.configure_arm("ANCHOR")
    model = source.RawSequenceFamilyModel(seed=84503)
    x = sample_rows()
    model.set_standardization(x)
    model.w_point1 += 0.03125
    p, norm = arrays(model)
    cache = model._forward_core(x)
    summary = independent.forward_summary(x, p, norm)
    assert np.array_equal(summary, cache["summary"])
    family, abstain = independent.family_outputs(x, summary, p, norm)
    expected_family, expected_abstain = model.predict_family(x)
    assert np.array_equal(family, expected_family)
    assert np.array_equal(abstain, expected_abstain)
    center = independent.centers(x, True, norm)
    hidden = independent.response_hidden(summary, source.gate.Q, p, norm)
    response = ((hidden @ p["w_out"] + p["b_out"])[:, :, 0]
                * norm["y_sd"] + center[:, None])
    assert np.array_equal(response, model.predict_response(x, source.gate.Q))


def test_center_semantics_global_vs_valid_median():
    x = sample_rows(n=3)
    norm = {"x_mean": 0.0, "x_sd": 1.0, "y_mean": 2.75, "y_sd": 4.0}
    assert np.array_equal(independent.centers(x, False, norm), np.full(3, 2.75))
    expected = np.median(x[:, :9, 1], axis=1)
    assert np.array_equal(independent.centers(x, True, norm), expected)
    changed = x.copy()
    changed[:, 9:, 1] = 1e100
    assert np.array_equal(independent.centers(changed, True, norm), expected)


def rows(improved, passed):
    out = []
    for i, arm in enumerate(independent.ARMS):
        original = 2.0
        new = original - 0.5 if improved[i] else original + 0.25
        if passed[i]:
            new = 0.5
        out.append({"arm": arm, "original_nmse": original, "ols_nmse": new,
                    "delta_nmse": new - original, "ols_nmse_gate_pass": bool(new <= 0.5)})
    return out


def test_verdict_replacement_requires_all_improved_and_all_pass():
    decision = independent.adjudicate(rows([True] * 4, [True] * 4), [], [])
    assert decision == {"technical_status": "PASS",
                        "verdict": "RESPONSE_READOUT_REPLACEMENT_CANDIDATE_SCOPED",
                        "gate_pass_arms": list(independent.ARMS)}


def test_verdict_consistent_gain_but_insufficient():
    decision = independent.adjudicate(rows([True] * 4, [True, False, False, False]), [], [])
    assert decision["verdict"] == "RESPONSE_READOUT_CONSISTENT_GAIN_BUT_INSUFFICIENT"
    assert decision["gate_pass_arms"] == ["BASE"]


def test_verdict_partial_gain_is_not_cherry_picked():
    decision = independent.adjudicate(rows([True, False, True, False], [True, False, True, False]), [], [])
    assert decision["verdict"] == "RESPONSE_READOUT_NO_CONSISTENT_GAIN"


def test_verdict_any_technical_failure_is_null_and_clears_gate_arms():
    good = rows([True] * 4, [True] * 4)
    assert independent.adjudicate(good, [], ["x"])["verdict"] is None
    failed = independent.adjudicate(good, [{"arm": "BASE"}], [])
    assert failed["technical_status"] == "FAIL" and failed["gate_pass_arms"] == []


def test_changing_only_readout_preserves_family_and_abstain_exactly():
    source.configure_arm("BASE")
    model = source.RawSequenceFamilyModel(seed=84504)
    x = sample_rows()
    x0 = x.copy()
    x0[:, 6:] = 0.0
    before = (*model.predict_family(x0), *model.predict_family(x))
    frozen = {name: value.copy() for name, value in model.params().items()
              if name not in ("w_out", "b_out")}
    norm = {name: np.array(getattr(model, name))
            for name in ("x_mean", "x_sd", "y_mean", "y_sd")}
    model.w_out += 3.0
    model.b_out -= 2.0
    after = (*model.predict_family(x0), *model.predict_family(x))
    assert all(np.array_equal(a, b) for a, b in zip(before, after))
    assert all(np.array_equal(value, model.params()[name]) for name, value in frozen.items())
    assert all(np.array_equal(value, np.array(getattr(model, name))) for name, value in norm.items())


def test_runner_sentinel_refuses_second_orchestration(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / runner.ATTEMPT_SENTINEL).write_text("already used\n", encoding="utf-8")
    assert runner.run_all(tmp_path, Path(sys.executable)) == 125
    assert list((tmp_path / "results").glob("0845_c1_response_ols_*.json")) == []


def test_runner_memory_job_and_nonempty_exact_check_set():
    job = runner.make_memory_job()
    try:
        assert job
    finally:
        runner.ctypes.windll.kernel32.CloseHandle(job)
    assert not runner.checks_valid({"schema": runner.SUCCESS_SCHEMA, "checks": {}})
    checks = {name: True for name in runner.REQUIRED_CHECKS}
    assert runner.checks_valid({"schema": runner.SUCCESS_SCHEMA, "checks": checks})


def test_independent_recompute_does_not_import_diagnostic_driver():
    text = Path(independent.__file__).read_text(encoding="utf-8")
    assert "import m8_0845_response_readout_ols" not in text
    payload = json.loads((ROOT / "results" / "0841_c1_base.json").read_text(encoding="utf-8"))
    assert payload["weights_sha256"] == independent.EXPECTED_SOURCE["BASE"][1]
