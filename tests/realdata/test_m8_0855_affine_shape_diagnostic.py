"""0855/0856 frozen affine-shape contracts; never executes formal inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_0855_affine_shape_diagnostic as diagnostic  # noqa: E402
import m8_0855_independent_recompute as independent  # noqa: E402
import m8_0855_sequential_runner as runner  # noqa: E402


def test_spec_hashes_and_no_final_interface():
    for key, path in diagnostic.SPEC_PATHS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == diagnostic.SPEC_HASHES[key]
    for key, path in diagnostic.UPSTREAM_SPEC_PATHS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == diagnostic.UPSTREAM_SPEC_HASHES[key]
    assert hashlib.sha256(diagnostic.UPSTREAM_0849_PATH.read_bytes()).hexdigest() == diagnostic.UPSTREAM_0849_SHA256
    for path, expected in runner.SPEC.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    assert not hasattr(diagnostic, "FINAL_SEEDS")
    assert not hasattr(independent, "FINAL_SEEDS")


def test_pure_gain_is_exactly_affine_repairable():
    target = np.linspace(-2.0, 3.0, 25)
    row = diagnostic.affine_row(3.25 * target, target, 2.0)
    assert row["gain"] == pytest.approx(1.0 / 3.25)
    assert row["intercept"] == pytest.approx(0.0, abs=1e-15)
    assert row["affine_nmse"] == pytest.approx(0.0, abs=1e-30)


def test_pure_translation_has_unit_gain():
    target = np.linspace(-2.0, 3.0, 25)
    row = diagnostic.affine_row(target + 4.25, target, 2.0)
    assert row["gain"] == pytest.approx(1.0)
    assert row["intercept"] == pytest.approx(-4.25)
    assert row["affine_nmse"] == pytest.approx(0.0, abs=1e-30)


def test_gain_and_translation_combination_is_exact():
    target = np.linspace(-1.0, 2.0, 25)
    row = diagnostic.affine_row(-2.5 * target + 7.0, target, 1.5)
    assert row["gain"] == pytest.approx(-0.4)
    assert row["intercept"] == pytest.approx(2.8)
    assert row["affine_prediction"] == pytest.approx(target)


def test_non_affine_shape_residual_remains_positive():
    target = np.linspace(-1.0, 1.0, 25)
    row = diagnostic.affine_row(target * target, target, 1.0)
    assert row["affine_nmse"] > 0
    assert row["affine_nmse"] <= row["shape_nmse"]


def test_exact_zero_prediction_variance_is_frozen_zero_gain():
    constant = diagnostic.affine_row(np.ones(25), np.zeros(25), 2.0)
    assert constant["gain"] == 0.0 and constant["intercept"] == 0.0
    assert constant["affine_nmse"] == 0.0
    target = np.linspace(-3.0, 2.0, 25)
    nonconstant = diagnostic.affine_row(np.ones(25), target, 2.0)
    assert nonconstant["gain"] == 0.0
    assert nonconstant["intercept"] == pytest.approx(np.mean(target))
    assert nonconstant["affine_nmse"] == pytest.approx(np.var(target) / 2.0)


def test_reconstruction_tolerance_boundary_and_scaling_are_fail_closed():
    boundary = 1e-12
    assert diagnostic.reconstruction_close([0.0], [boundary])
    assert not diagnostic.reconstruction_close([0.0], [np.nextafter(boundary, np.inf)])
    assert diagnostic.reconstruction_close([boundary], [0.0])
    assert not diagnostic.reconstruction_close([np.nextafter(boundary, np.inf)], [0.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_reconstruction_and_rows_reject_nonfinite(bad):
    assert not diagnostic.reconstruction_close([bad], [0.0])
    assert not diagnostic.reconstruction_close([0.0], [bad])
    pred, target = np.ones(25), np.zeros(25)
    pred[3] = bad
    with pytest.raises(ValueError):
        diagnostic.affine_row(pred, target, 1.0)
    with pytest.raises(ValueError):
        independent.independent_row(pred, target, 1.0)
    assert not independent.close(bad, 0.0)
    assert not independent.close(0.0, bad)


@pytest.mark.parametrize("scale", [0.0, -1.0, np.nan, np.inf])
def test_invalid_scale_fails_closed(scale):
    with pytest.raises(ValueError):
        diagnostic.affine_row(np.ones(25), np.zeros(25), scale)
    with pytest.raises(ValueError):
        independent.independent_row(np.ones(25), np.zeros(25), scale)


def test_random_independent_lstsq_matches_centered_formula():
    rng = np.random.default_rng(85501)
    pred, target = rng.normal(size=25), rng.normal(size=25)
    main = diagnostic.affine_row(pred, target, 1.75)
    other = independent.independent_row(pred, target, 1.75)
    assert set(main) == set(other)
    for key in main:
        assert independent.close(main[key], other[key])


def test_saved_nmse_tampering_fails_closed_in_both_implementations():
    pred, target = np.linspace(-1, 1, 25), np.zeros(25)
    good = diagnostic.affine_row(pred, target, 2.0)["total_nmse"]
    diagnostic.affine_row(pred, target, 2.0, good)
    independent.independent_row(pred, target, 2.0, good)
    for function in (diagnostic.affine_row, independent.independent_row):
        with pytest.raises(ValueError, match="NMSE"):
            function(pred, target, 2.0, good + 1e-6)
        with pytest.raises(ValueError, match="NMSE"):
            function(pred, target, 2.0, np.nan)


def test_macro_average_is_row_nmse_average():
    rows = [{"total_nmse": 10.0, "center_nmse": 9.0, "shape_nmse": 1.0, "affine_nmse": 0.25},
            {"total_nmse": 2.0, "center_nmse": 0.0, "shape_nmse": 2.0, "affine_nmse": 0.75}]
    out = diagnostic.aggregate(rows)
    assert out["total_nmse"] == 6.0
    assert out["shape_nmse"] == 1.5
    assert out["affine_nmse"] == 0.5
    assert independent.aggregate(rows) == out


def metric(affine):
    return {"total_nmse": 10.0, "center_nmse": 9.0, "shape_nmse": 1.0, "affine_nmse": affine}


def complete(affine):
    return {f"{arm}:{head}": metric(affine) for arm in diagnostic.ARMS for head in diagnostic.HEADS}


def test_two_verdicts_and_exact_surface_coverage():
    assert diagnostic.adjudicate(complete(0.5)) == "FROZEN_RESPONSE_AFFINE_SHAPE_SUFFICIENT_DIAGNOSTIC"
    just_over = np.nextafter(0.5, np.inf)
    assert diagnostic.adjudicate(complete(just_over)) == "FROZEN_RESPONSE_NOT_CONSISTENTLY_AFFINE_REPAIRABLE"
    mixed = complete(0.25)
    mixed["BASE:original"] = metric(0.75)
    assert diagnostic.adjudicate(mixed) == "FROZEN_RESPONSE_NOT_CONSISTENTLY_AFFINE_REPAIRABLE"
    with pytest.raises(ValueError, match="eight"):
        diagnostic.adjudicate({})


def formal_fields(metrics):
    return {"technical_status": "PASS", "verdict": diagnostic.adjudicate(metrics),
            "diagnostic_pass_surfaces": sorted(key for key, value in metrics.items()
                                               if value["affine_nmse"] <= 0.50),
            "selected_arm": None, "gate_pass_arms": [], "final_evaluated": False}


def test_incomplete_or_crossed_threshold_verdict_is_exact_mismatch():
    metrics = complete(0.5)
    formal = formal_fields(metrics)
    verdict, surfaces, mismatches = independent.compare_adjudication_fields(formal, metrics)
    assert verdict == formal["verdict"] and len(surfaces) == 8 and mismatches == []
    changed = complete(0.5)
    changed["BASE:original"] = metric(np.nextafter(0.5, np.inf))
    assert independent.close(metrics["BASE:original"]["affine_nmse"],
                             changed["BASE:original"]["affine_nmse"])
    verdict, surfaces, mismatches = independent.compare_adjudication_fields(formal, changed)
    assert "adjudication:verdict" in mismatches
    assert "adjudication:diagnostic_pass_surfaces" in mismatches


def test_non_float_adjudication_fields_require_exact_type_and_value():
    metrics = complete(0.25)
    formal = formal_fields(metrics)
    formal["final_evaluated"] = 0
    _, _, mismatches = independent.compare_adjudication_fields(formal, metrics)
    assert "adjudication:final_evaluated" in mismatches


def test_family_schema_rejects_unknown_missing_and_length_mismatch():
    rows = [metric(0.25) for _ in diagnostic.FAMILIES]
    sources = [{"true": family} for family in diagnostic.FAMILIES]
    assert list(diagnostic.per_family(rows, sources)) == list(diagnostic.FAMILIES)
    for bad in (sources[:4], sources[:4] + [{"true": "unknown"}], sources + [{"true": "bump"}]):
        with pytest.raises(RuntimeError, match="family"):
            diagnostic.per_family(rows if len(bad) == 5 else rows[:len(bad)], bad)


def test_recompute_tolerance_boundary_is_fail_closed_above():
    assert independent.close(1e-10, 0.0)
    assert not independent.close(np.nextafter(1e-10, np.inf), 0.0)


def test_repeat_execution_is_refused_before_any_scientific_read(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / runner.SENTINEL).write_text("occupied", encoding="utf-8")
    assert runner.run_all(tmp_path) == 125
    assert not (tmp_path / "logs").exists()


def meta_row(task_index):
    return {"seed": 1, "task_index": task_index, "task_key": f"1:{task_index}",
            "var": 0, "true": "linear"}


def test_cross_arm_metadata_and_count_are_exact():
    rows = [meta_row(0), meta_row(1)]
    reference = diagnostic.bind_metadata(rows, None)
    assert diagnostic.bind_metadata(rows, reference) == reference
    for changed in (rows[:1], rows + [meta_row(2)], [meta_row(0), meta_row(9)]):
        with pytest.raises(RuntimeError, match="metadata/count"):
            diagnostic.bind_metadata(changed, reference)


def test_independent_rejects_missing_or_extra_formal_rows():
    independent.require_output_row_count([{}, {}, {}, {}], 1)
    for rows in ([], [{}, {}, {}, {}, {}]):
        with pytest.raises(RuntimeError, match="row count"):
            independent.require_output_row_count(rows, 1)


def test_runner_spec_hash_failure_is_persisted_before_launch(tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    monkeypatch.setitem(runner.SPEC, next(iter(runner.SPEC)), "0" * 64)
    assert runner.run_all(tmp_path) == 1
    payload = json.loads(runner.output_path(tmp_path, 1).read_text(encoding="utf-8"))
    assert payload["technical_failure"]["type"] == "SpecHash"
    assert payload["verdict"] is None and payload["final_evaluated"] is False


def test_dual_mismatch_persists_failure_and_retains_originals(tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    (tmp_path / "logs" / "automation").mkdir(parents=True)
    monkeypatch.setattr(runner.limits, "available_physical_bytes", lambda: runner.limits.MIN_FREE_BYTES)
    monkeypatch.setattr(runner.limits, "make_memory_job", lambda: object())
    monkeypatch.setattr(runner.limits, "assign_memory_job", lambda job, process: None)
    monkeypatch.setattr(runner.ctypes.windll.kernel32, "CloseHandle", lambda handle: None)

    class FakeProcess:
        def __init__(self, command, **kwargs):
            run_id = int(command[command.index("--run-id") + 1])
            payload = {"schema": runner.SUCCESS_SCHEMA,
                       "checks": {key: True for key in runner.CHECK_KEYS},
                       "verdict": "TEST_ONLY", "marker": run_id}
            runner.output_path(tmp_path, run_id).write_text(json.dumps(payload), encoding="utf-8")

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

        def kill(self):
            raise AssertionError("successful fake process must not be killed")

    monkeypatch.setattr(runner.subprocess, "Popen", FakeProcess)
    assert runner.run_all(tmp_path) == 1
    one = runner.output_path(tmp_path, 1).read_text(encoding="utf-8")
    two = runner.output_path(tmp_path, 2).read_text(encoding="utf-8")
    assert json.loads(one)["marker"] == 1 and json.loads(two)["marker"] == 2
    assert one != two and (tmp_path / "results" / runner.SENTINEL).exists()
    failure = json.loads((tmp_path / "results" / runner.RUNNER_FAILURE).read_text(encoding="utf-8"))
    assert failure["technical_status"] == "FAIL"
    assert failure["technical_failure"]["type"] == "DualRunMismatch"
    assert failure["verdict"] is None and failure["gate_pass_arms"] == []
    assert failure["final_evaluated"] is False


def test_resource_query_failure_writes_failure_and_retains_sentinel(tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(runner.limits, "available_physical_bytes",
                        lambda: (_ for _ in ()).throw(OSError("memory query failed")))
    assert runner.run_all(tmp_path) == 1
    assert (tmp_path / "results" / runner.SENTINEL).exists()
    payload = json.loads(runner.output_path(tmp_path, 1).read_text(encoding="utf-8"))
    assert payload["schema"] == runner.FAILURE_SCHEMA
    assert payload["technical_status"] == "FAIL"
    assert payload["technical_failure"]["type"] == "ResourceQuery"
    assert payload["verdict"] is None and payload["final_evaluated"] is False
