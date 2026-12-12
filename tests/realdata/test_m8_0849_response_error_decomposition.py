"""0849/0850 frozen decomposition contracts; never executes formal inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "logs" / "automation"))
import m8_0849_independent_recompute as independent  # noqa: E402
import m8_0849_response_error_decomposition as diagnostic  # noqa: E402
import m8_0849_sequential_runner as runner  # noqa: E402


def test_spec_hashes_and_no_final_interface():
    for key, path in diagnostic.SPEC_PATHS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == diagnostic.SPEC_HASHES[key]
    assert not hasattr(diagnostic, "FINAL_SEEDS")
    assert not hasattr(independent, "FINAL_SEEDS")


def test_pure_translation_has_zero_shape_error():
    target = np.linspace(-2.0, 3.0, 25)
    row = diagnostic.decompose_row(target + 4.25, target, 2.0)
    assert row["offset"] == pytest.approx(4.25)
    assert row["shape_nmse"] == pytest.approx(0.0, abs=1e-30)
    assert row["center_nmse"] == pytest.approx(4.25**2 / 2.0)
    assert row["total_nmse"] == pytest.approx(row["center_nmse"])


def test_zero_mean_error_is_entirely_shape():
    target = np.zeros(25)
    pred = np.linspace(-3.0, 3.0, 25)
    row = diagnostic.decompose_row(pred, target, 4.0)
    assert row["center_nmse"] == 0.0
    assert row["total_nmse"] == pytest.approx(row["shape_nmse"])


def test_random_identity_and_independent_formula_match():
    rng = np.random.default_rng(84901)
    pred, target = rng.normal(size=25), rng.normal(size=25)
    main = diagnostic.decompose_row(pred, target, 1.75)
    other = independent.independent_row(pred, target, 1.75)
    for key in main:
        assert independent.close(main[key], other[key])
    assert main["total_nmse"] == pytest.approx(main["center_nmse"] + main["shape_nmse"])


def test_macro_share_is_ratio_of_macro_errors_not_mean_row_share():
    rows = [{"total_nmse": 10.0, "center_nmse": 9.0, "shape_nmse": 1.0},
            {"total_nmse": 1.0, "center_nmse": 0.0, "shape_nmse": 1.0}]
    out = diagnostic.aggregate(rows)
    assert out["total_nmse"] == 5.5
    assert out["center_share"] == pytest.approx(4.5 / 5.5)
    assert out["center_share"] != pytest.approx((0.9 + 0.0) / 2.0)
    with pytest.raises(ValueError, match="positive"):
        diagnostic.aggregate([{"total_nmse": 0.0, "center_nmse": 0.0, "shape_nmse": 0.0}])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_inputs_fail_closed(bad):
    pred, target = np.ones(25), np.zeros(25)
    pred[3] = bad
    with pytest.raises(ValueError):
        diagnostic.decompose_row(pred, target, 1.0)
    assert not independent.close(bad, 0.0)
    assert not independent.close(0.0, bad)


@pytest.mark.parametrize("scale", [0.0, -1.0, np.nan, np.inf])
def test_invalid_scale_fails_closed(scale):
    with pytest.raises(ValueError):
        diagnostic.decompose_row(np.ones(25), np.zeros(25), scale)


def test_saved_nmse_tampering_fails_closed():
    pred, target = np.ones(25), np.zeros(25)
    good = diagnostic.decompose_row(pred, target, 2.0)["total_nmse"]
    diagnostic.decompose_row(pred, target, 2.0, good)
    with pytest.raises(ValueError, match="saved NMSE"):
        diagnostic.decompose_row(pred, target, 2.0, good + 1e-6)


def metric(shape, center):
    return {"shape_nmse": shape, "center_nmse": center, "total_nmse": shape + center}


def complete(shape, center):
    return {f"{arm}:{head}": metric(shape, center) for arm in diagnostic.ARMS for head in diagnostic.HEADS}


def test_all_three_verdicts_and_branch_order():
    assert diagnostic.adjudicate(complete(0.5, 10.0)) == "ORACLE_TRANSLATION_RESPONSE_GATE_PASS_DIAGNOSTIC"
    assert diagnostic.adjudicate(complete(0.500001, 10.0)) == "CENTER_TRANSLATION_DOMINANT_BUT_SHAPE_GATE_FAIL"
    mixed = complete(2.0, 10.0)
    mixed["BASE:original"] = metric(2.0, 1.0)
    assert diagnostic.adjudicate(mixed) == "CENTER_TRANSLATION_NOT_CONSISTENTLY_DOMINANT"
    with pytest.raises(ValueError, match="eight"):
        diagnostic.adjudicate({})


def test_recompute_tolerance_boundary_is_fail_closed_above():
    assert independent.close(1e-10, 0.0)
    assert not independent.close(1.0001e-10, 0.0)


def test_repeat_execution_is_refused_before_any_scientific_read(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / runner.SENTINEL).write_text("occupied", encoding="utf-8")
    assert runner.run_all(tmp_path) == 125
    assert not (tmp_path / "logs").exists()


def meta_row(task_index):
    return {"seed": 1, "task_index": task_index, "task_key": f"1:{task_index}",
            "var": 0, "true": "D2"}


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


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_saved_nmse_fails_closed(bad):
    with pytest.raises(ValueError, match="saved NMSE"):
        diagnostic.decompose_row(np.ones(25), np.zeros(25), 1.0, bad)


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
