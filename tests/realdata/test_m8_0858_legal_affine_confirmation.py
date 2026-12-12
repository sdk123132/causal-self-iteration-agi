"""0858 legal-record affine contracts; synthetic data only, never formal train/selection execution."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_0841_capacity_anchor_diagnostic as base  # noqa: E402
import m8_0858_legal_affine_confirmation as confirmation  # noqa: E402
import m8_0858_independent_recompute as independent  # noqa: E402
import m8_0858_sequential_runner as runner  # noqa: E402


def legal_records(n=2, seed=85850):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 12, 4), dtype=np.float64)
    x[:, :4, 0] = rng.uniform(-0.9, 0.9, (n, 4))
    x[:, :4, 1] = rng.normal(size=(n, 4))
    x[:, 4:9, 0] = confirmation.Q_TRAIN
    x[:, 4:9, 1] = rng.normal(size=(n, 5))
    x[:, 4:9, 2] = 1.0
    x[:, :9, 3] = 1.0
    return x


def test_frozen_spec_hash_and_no_final_interface():
    expected = "fd25143fa5f1f09ce2cd8861cc9798f969d109d05d1b5558e19aadca5cb2166a"
    assert hashlib.sha256(confirmation.SPEC_PATH.read_bytes()).hexdigest() == expected
    assert confirmation.SPEC_SHA256 == runner.SPEC_SHA256 == independent.SPEC_SHA256 == expected
    assert not hasattr(confirmation, "FINAL_SEEDS")
    assert not hasattr(independent, "FINAL_SEEDS")
    assert not hasattr(runner, "FINAL_SEEDS")


def test_exact_positive_and_negative_affine_recovery():
    x = legal_records()
    target = x[:, :, 1][(x[:, :, 2] == 1.0) & (x[:, :, 3] == 1.0)].reshape(len(x), 5)
    grid = np.linspace(-1.0, 1.0, 25)
    for scale, offset in ((2.0, 3.0), (-3.0, 1.0)):
        raw_train = scale * target + offset
        raw_grid = np.broadcast_to(scale * grid + offset, (len(x), 25))
        result = confirmation.calibrate_response(x, raw_train, raw_grid)
        assert result["query_pred"] == pytest.approx(np.broadcast_to(grid, (len(x), 25)), abs=1e-12)
        other = independent.calibrate_independent(x, raw_train, raw_grid)
        assert other[3] == pytest.approx(result["query_pred"], abs=1e-12)


def test_zero_prediction_variance_is_frozen_constant_legal_mean():
    x = legal_records(1)
    target = x[:, :, 1][(x[:, :, 2] == 1.0) & (x[:, :, 3] == 1.0)].reshape(1, 5)
    result = confirmation.calibrate_response(x, np.ones((1, 5)), np.ones((1, 25)))
    assert result["gain"].tolist() == [0.0]
    assert result["intercept"] == pytest.approx(target.mean(axis=1))
    assert result["query_pred"] == pytest.approx(np.repeat(target.mean(axis=1)[:, None], 25, axis=1))
    other = independent.calibrate_independent(x, np.ones((1, 5)), np.ones((1, 25)))
    assert other[1].tolist() == [0.0]
    assert other[3] == pytest.approx(result["query_pred"])


def test_pp_zero_underflow_uses_frozen_zero_gain_not_denominator_branch():
    x = legal_records(1)
    raw5 = np.zeros((1, 5), dtype=np.float64)
    raw5[0, -1] = 1.965e-162
    raw25 = np.zeros((1, 25), dtype=np.float64)
    pp = float(np.mean((raw5[0] - raw5[0].mean()) ** 2))
    denominator = float(np.sum((raw5[0] - raw5[0].mean()) ** 2))
    assert pp == 0.0 and denominator > 0.0
    result = confirmation.calibrate_response(x, raw5, raw25)
    assert result["pp"].tolist() == [0.0] and result["gain"].tolist() == [0.0]
    other = independent.calibrate_independent(x, raw5, raw25)
    assert other[1].tolist() == [0.0]
    assert other[3] == pytest.approx(result["query_pred"])


def test_calibration_rejects_bad_mask_query_shape_and_nonfinite():
    x = legal_records(1)
    raw5, raw25 = np.arange(5, dtype=float)[None, :], np.arange(25, dtype=float)[None, :]
    for bad in (np.nan, np.inf, -np.inf):
        changed = x.copy()
        changed[0, 4, 1] = bad
        with pytest.raises(ValueError, match="finite"):
            confirmation.calibrate_response(changed, raw5, raw25)
    changed = x.copy()
    changed[0, 4, 0] = 0.1
    with pytest.raises(ValueError, match="order"):
        confirmation.calibrate_response(changed, raw5, raw25)
    changed = x.copy()
    changed[0, 4, 3] = 0.0
    with pytest.raises(ValueError, match="five"):
        confirmation.calibrate_response(changed, raw5, raw25)
    with pytest.raises(ValueError, match="shape"):
        confirmation.calibrate_response(x, raw5[:, :4], raw25)


def test_evaluation_targets_are_not_in_calibrator_interface_or_source():
    assert list(inspect.signature(confirmation.calibrate_response).parameters) == ["x", "raw_train", "raw_grid"]
    source = inspect.getsource(confirmation.calibrate_response)
    assert "query_grid_targets" not in source
    assert "query_target" not in source
    assert "functions" not in source


def test_random_main_and_independent_lstsq_calibration_agree():
    x = legal_records(8, seed=85851)
    rng = np.random.default_rng(85852)
    raw5, raw25 = rng.normal(size=(8, 5)), rng.normal(size=(8, 25))
    main = confirmation.calibrate_response(x, raw5, raw25)
    target, gain, intercept, calibrated = independent.calibrate_independent(x, raw5, raw25)
    assert target == pytest.approx(main["legal_intervention_target"])
    assert gain == pytest.approx(main["gain"])
    assert intercept == pytest.approx(main["intercept"])
    assert calibrated == pytest.approx(main["query_pred"])


def complete_metrics():
    return {"per_var_acc": 0.65, "min_recall": 0.35, "max_confusion_offdiag": 0.80,
            "joint_acc": 0.35, "brier_mean": 0.70, "entropy_mean": 0.20,
            "abstain0_correct": 0.95, "abstain6_false": 0.05, "nmse": 0.50,
            "recall": {family: 1.0 for family in confirmation.FAMS}}


def complete_family_response(bump=0.50):
    return {family: {"n": 2, "nmse": 0.25} for family in confirmation.FAMS} | {"bump": {"n": 2, "nmse": bump}}


def complete_oracle():
    return {"per_var_acc": 0.90, "recall": {family: 1.0 for family in confirmation.FAMS}}


def complete_negative():
    return {"n_perm": 10, "perm_seeds": confirmation.PERM_SEEDS,
            "accs": [0.0] * 10, "mean_acc": 0.0, "max_acc": 0.0}


def test_all_old_gates_and_stricter_bump_threshold_are_enforced():
    parity = {"exact": True, "parameter_count": 5687}
    args = (complete_metrics(), complete_family_response(), complete_oracle(), parity,
            True, True, complete_negative())
    checks = confirmation.selection_checks(*args)
    assert all(checks.values())
    changed = list(args)
    changed[1] = complete_family_response(np.nextafter(0.50, np.inf))
    assert not confirmation.selection_checks(*changed)["bump_response_nmse_le_0.50"]
    changed = list(args)
    changed[2] = complete_oracle() | {"per_var_acc": np.nextafter(0.90, -np.inf)}
    assert not confirmation.selection_checks(*changed)["oracle_acc_ge_0.90"]


def response_rows_by_family():
    rows = []
    for family in confirmation.FAMS:
        for index in range(2):
            prediction = np.ones(25) if family == "bump" else np.zeros(25)
            rows.append({"true": family, "query_pred": prediction.tolist(),
                         "query_target": np.zeros(25).tolist(), "task_scale": 1.0})
    return rows


def test_family_response_macro_exposes_bump_failure():
    result = confirmation.response_by_family(response_rows_by_family())
    other = independent.response_by_family(response_rows_by_family())
    assert result["bump"]["nmse"] == pytest.approx(1.0)
    assert all(result[family]["nmse"] == 0.0 for family in confirmation.FAMS if family != "bump")
    assert result == other


def test_independent_same_has_frozen_tolerance_and_exact_nonfloat_types():
    assert independent.same(1e-10, 0.0)
    assert not independent.same(np.nextafter(1e-10, np.inf), 0.0)
    assert not independent.same(False, 0)
    assert not independent.same(None, 0)
    assert not independent.same(float("nan"), float("nan"))


def test_independent_forward_matches_base_and_save_reload(tmp_path):
    x = legal_records(4, seed=85853)
    base.configure_arm("BASE")
    model = base.RawSequenceFamilyModel(seed=confirmation.MODEL_SEED)
    model.set_standardization(x)
    path = tmp_path / "weights.json"
    model.save_json(path)
    weights = independent.load_weights(path)
    p, a, raw = independent.forward(weights, x, confirmation.Q_TRAIN)
    expected_p, expected_a = model.predict_family(x)
    expected_raw = model.predict_response(x, confirmation.Q_TRAIN)
    assert np.array_equal(p, expected_p)
    assert np.array_equal(a, expected_a)
    assert np.array_equal(raw, expected_raw)
    assert independent.model_digest(weights) == model.digest()
    with pytest.raises(ValueError, match="zero"):
        independent.forward(weights, np.zeros((1, 12, 4)), confirmation.Q_TRAIN)


def test_legacy_raw_and_calibrated_parity_is_exact():
    base.configure_arm("BASE")
    parity = confirmation.legacy_parity_check()
    assert parity["exact"] and parity["raw_exact"] and parity["calibrated_exact"]
    assert parity["parameter_count"] == 5687


def runner_payload(science_failed=False, technical_failed=False):
    checks = {key: True for key in runner.EXPECTED_CHECKS}
    if science_failed:
        checks["nmse_le_0.50"] = False
    if technical_failed:
        checks["reload_exact"] = False
    candidate = all(checks.values())
    return {"schema": runner.SUCCESS_SCHEMA, "technical_status": "PASS", "checks": checks,
            "selection_candidate": candidate,
            "candidate_verdict": runner.PASS if candidate else runner.FAIL,
            "final_evaluated": False}


def test_runner_accepts_clean_science_failure_but_rejects_technical_failure():
    assert runner.validate_success(runner_payload())
    assert runner.validate_success(runner_payload(science_failed=True))
    assert not runner.validate_success(runner_payload(technical_failed=True))
    malformed = runner_payload()
    malformed["checks"]["final_extra"] = True
    assert not runner.validate_success(malformed)


def test_dual_mismatch_persists_failure_and_retains_originals(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    runner.output_path(tmp_path, 1).write_text("one\n", encoding="utf-8")
    runner.output_path(tmp_path, 2).write_text("two\n", encoding="utf-8")
    assert not runner.finish_dual(tmp_path)
    assert runner.output_path(tmp_path, 1).read_text(encoding="utf-8") == "one\n"
    assert runner.output_path(tmp_path, 2).read_text(encoding="utf-8") == "two\n"
    failure = json.loads((results / runner.RUNNER_FAILURE).read_text(encoding="utf-8"))
    assert failure["technical_failure"]["type"] == "DualRunMismatch"
    assert failure["verdict"] is None and failure["gate_pass_arms"] == []


def make_prerequisites(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "results").mkdir()
    spec = tmp_path / runner.SPEC_REL
    spec.write_bytes((ROOT / runner.SPEC_REL).read_bytes())
    reviews = {"authorized": True, "final_evaluated": False,
               "specification": [{"sha256": runner.SPEC_SHA256, "verdict": "SPEC_PASS", "blocking": 0}],
               "implementation": [{"verdict": "IMPLEMENTATION_PASS", "blocking": 0}]}
    review_path = tmp_path / "results" / "0858_c1_prereg_reviews.json"
    review_path.write_text(json.dumps(reviews), encoding="utf-8")
    protected = {runner.SPEC_REL, "results/0858_c1_prereg_reviews.json"}
    for relative in runner.required_manifest_files(ROOT):
        if relative in protected:
            continue
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / relative).read_bytes())
    files = {relative: runner.sha256_file(tmp_path / relative)
             for relative in runner.required_manifest_files(tmp_path)}
    manifest_path = tmp_path / "results" / "0858_c1_legal_affine_execution_manifest.json"
    manifest_path.write_text(json.dumps({"schema": "causal-rsi-0858-execution-manifest-v1",
                                         "spec_sha256": runner.SPEC_SHA256,
                                         "final_evaluated": False, "files": files}), encoding="utf-8")
    preflight = {"schema": "causal-rsi-0858-preflight-v1", "status": "PASS",
                 "spec_sha256": runner.SPEC_SHA256, "manifest_sha256": runner.sha256_file(manifest_path),
                 "reviews_sha256": runner.sha256_file(review_path),
                 "available_physical_bytes": runner.limits.MIN_FREE_BYTES,
                 "stop_absent": True, "outputs_absent": True, "final_evaluated": False}
    (tmp_path / "results" / "0858_c1_legal_affine_preflight.json").write_text(json.dumps(preflight), encoding="utf-8")


def test_prerequisites_bind_spec_reviews_manifest_preflight_and_absent_outputs(tmp_path):
    make_prerequisites(tmp_path)
    runner.validate_prerequisites(tmp_path)
    spec = tmp_path / runner.SPEC_REL
    spec.write_text("tampered", encoding="utf-8")
    with pytest.raises(RuntimeError, match="specification hash"):
        runner.validate_prerequisites(tmp_path)


def test_local_import_closure_covers_environment_and_package_initializers():
    closure = runner.local_import_closure(ROOT)
    assert {"logs/automation/m8_c2hybrid_bald_hetero.py",
            "src/causal_rsi/__init__.py", "src/causal_rsi/drive/__init__.py",
            "src/causal_rsi/drive/causal_internalize.py",
            "src/causal_rsi/drive/neural.py"}.issubset(closure)


def test_manifest_requires_every_scientific_and_integrity_input(tmp_path):
    make_prerequisites(tmp_path)
    path = tmp_path / "results" / "0858_c1_legal_affine_execution_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["files"]["logs/automation/m8_c2hybrid_bald_hetero.py"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="required inputs missing"):
        runner.verify_manifest(tmp_path)


def test_postexecution_manifest_rehash_detects_input_drift(tmp_path):
    make_prerequisites(tmp_path)
    bound = runner.validate_prerequisites(tmp_path)
    runner.verify_postexecution(tmp_path, bound)
    drift = tmp_path / "src" / "causal_rsi" / "drive" / "causal_internalize.py"
    with drift.open("a", encoding="utf-8") as stream:
        stream.write("\n# post-execution drift fixture\n")
    with pytest.raises(RuntimeError, match="manifest input mismatch"):
        runner.verify_postexecution(tmp_path, bound)


def test_repeat_execution_is_refused_without_running_driver(tmp_path):
    make_prerequisites(tmp_path)
    (tmp_path / "results" / runner.SENTINEL).write_text("occupied", encoding="utf-8")
    assert runner.run_all(tmp_path) == 125
    assert not (tmp_path / "logs" / "automation" / "m8_0858_run1.stdout.log").exists()
    failure = json.loads((tmp_path / "results" / runner.RUNNER_FAILURE).read_text(encoding="utf-8"))
    assert failure["technical_failure"]["type"] == "PreExecution"
