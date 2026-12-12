"""0753 多变量 C1 判别力闸门契约测试。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "logs" / "automation" / "m8_c2_multivar_neural_gate.py"
SPEC = importlib.util.spec_from_file_location("m8_c2_multivar_neural_gate", DRIVER)
gate = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(gate)


def test_ninth_intervention_raises_instead_of_truncating():
    records = gate.VariableRecords()
    for i in range(8):
        records.add_intervention(float(i) / 10.0, float(i))
    with pytest.raises(gate.CapacityError):
        records.add_intervention(0.9, 1.0)
    assert len(records.intervention_x) == 8


def test_record_layout_flags_and_last_observation_fill():
    records = gate.VariableRecords()
    for x in (-0.4, 0.1, 0.3, 0.7):
        records.add_observation(x, x + 2.0)
    records.add_intervention(0.9, 2.9)
    rows = records.to_array()[0]
    assert rows.shape == (12, 3)
    assert rows[0, 2] == 0.0 and rows[4, 2] == 1.0
    assert rows[5:, 2].sum() == 0.0
    np.testing.assert_array_equal(rows[5:], np.repeat(rows[3:4], 7, axis=0))
    assert rows[4, 0] == 0.9 and rows[4, 1] == 2.9


def test_shared_noise_is_keyed_by_point_not_arm():
    a = gate.noise_value(88001, 3, 1, 0.45)
    b = gate.noise_value(88001, 3, 1, 0.45)
    c = gate.noise_value(88001, 3, 1, -0.45)
    assert a == b
    assert a != c


def test_brier_uniform_and_entropy_mean():
    p = np.full(5, 0.2)
    onehot = np.zeros(5)
    onehot[0] = 1.0
    brier = gate.brier_onehot(p, onehot)
    assert brier == pytest.approx(0.8)
    assert gate.entropy(p) == pytest.approx(np.log(5.0))


def test_nmse_uses_shared_task_scale_and_rejects_flat_task():
    pred = np.zeros(25)
    truth_i = np.linspace(-1.0, 1.0, 25)
    truth_j = np.linspace(1.0, -1.0, 25)
    value, scale = gate.task_nmse(pred, pred, truth_i, truth_j)
    assert scale > 0.0 and np.isfinite(value)
    with pytest.raises(gate.ApparatusError):
        gate.task_nmse(pred, pred, np.zeros(25), np.zeros(25))


def test_verdict_priority_direction_before_absolute():
    verdict = gate.stage_b_verdict(
        apparatus_ok=True,
        direction_fail=True,
        negative=True,
        active_joint=0.2,
        advantage=False,
        calibration=False,
        stable=False,
    )
    assert verdict == "C2_MULTIVAR_NEURAL_ACTIVE_DIRECTION_FAIL"
    verdict = gate.stage_b_verdict(
        apparatus_ok=True,
        direction_fail=False,
        negative=False,
        active_joint=0.59,
        advantage=True,
        calibration=True,
        stable=True,
    )
    assert verdict == "C2_MULTIVAR_NEURAL_ABSOLUTE_NOT_MET"


def test_stage_b_negative_uses_strict_losses_not_ties():
    # Five ties must not be converted into five losses.
    wins = {"fixed": 0, "random": 0}
    losses = {"fixed": 0, "random": 0}
    negative = gate.stage_b_negative(0.2, 0.6, 0.6, wins, losses)
    assert negative is False
    losses["fixed"] = 4
    assert gate.stage_b_negative(0.2, 0.6, 0.6, wins, losses) is True
    assert all(v == 0 for v in wins.values())


def test_stage_a_requires_every_gate():
    base = {
        "per_var_acc6": 0.8,
        "recall": {f: 0.8 for f in gate.FAMILIES},
        "max_confusion_offdiag": 0.2,
        "joint_acc6": 0.6,
        "brier_mean6": 0.4,
        "entropy_mean6": 1.0,
        "entropy_mean0": 1.2,
        "nmse6": 0.2,
        "gain06": 0.1,
        "all_families_present": True,
    }
    assert gate.stage_a_checks(base)["all_pass"] is True
    changed = dict(base, brier_mean6=0.71)
    assert gate.stage_a_checks(changed)["all_pass"] is False


def test_weight_manifest_matches_frozen_file():
    manifest = json.loads((ROOT / "results" / "0614_causal_internalize_final_weights_run1.json").read_text(encoding="utf-8"))
    assert manifest["prediction_mode"] == "local_cubic"
    assert gate.FROZEN_WEIGHTS_SHA256 == "5994d7d0966e4c6afa12b72bff8b09567b5f915bcc03f185482c95b6c54f4a4f"
