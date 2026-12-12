"""M8-C1a：神经因果内化的结构契约与装置检查。"""
from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np
import pytest

from causal_rsi.drive.causal_internalize import CausalInternalizationModel
from causal_rsi.drive.causal_worlds import generate_dataset, generate_mixed_training
from causal_rsi.drive.causal_worlds_multi import generate_structure_dataset


def _model(seed=5, **kwargs):
    return CausalInternalizationModel(hidden_dim=48, seed=seed, **kwargs)


def _records(seed=1, n=12, mark_intervention=False):
    rng = np.random.default_rng(seed)
    records = rng.normal(0.0, 0.5, size=(2, n, 3))
    records[:, :, 2] = 0.0
    if mark_intervention:
        records[:, 8:, 2] = 1.0
    return records


def test_prediction_shapes_and_abstention_range():
    model = _model()
    result = model.predict(_records(mark_intervention=True), np.array([0.0, 0.5]))
    assert result["prediction"].shape == (2,)
    assert result["abstention_probability"].shape == (2,)
    assert np.all(np.isfinite(result["prediction"]))
    assert np.all((0.0 <= result["abstention_probability"]) & (result["abstention_probability"] <= 1.0))


def test_predictions_are_query_conditioned():
    model = _model()
    records = _records(mark_intervention=True)
    queries = np.array([-0.7, 0.0, 0.7])
    batch = np.repeat(records[:1], 3, axis=0)
    result = model.predict(batch, queries)
    assert np.ptp(result["prediction"]) > 1e-8


@pytest.mark.parametrize("mode", ["attention", "local_linear", "local_cubic"])
def test_interventional_prediction_ignores_observation_values(mode):
    model = _model(17, prediction_mode=mode)
    records = _records(seed=8, mark_intervention=True)[:1].copy()
    changed = records.copy()
    changed[:, :8, 1] += 1000.0
    first = model.predict(records, np.array([0.2]))
    second = model.predict(changed, np.array([0.2]))
    assert first["prediction"][0] == pytest.approx(second["prediction"][0], rel=0, abs=1e-12)
    assert first["abstention_probability"][0] == pytest.approx(
        second["abstention_probability"][0], rel=0, abs=1e-12
    )


def test_abstention_head_uses_intervention_presence():
    model = _model()
    supported = _records(seed=3, mark_intervention=True)
    unsupported = supported.copy()
    unsupported[:, :, 2] = 0.0
    batch = np.concatenate((supported[:1], unsupported[:1]), axis=0)
    result = model.predict(batch, np.array([0.1, 0.1]))
    assert abs(
        result["abstention_probability"][0] - result["abstention_probability"][1]
    ) > 1e-6


def test_save_load_is_prediction_exact(tmp_path):
    model = _model(9)
    model.w1 += 0.5
    records = np.repeat(_records(seed=4, mark_intervention=True)[:1], 3, axis=0)
    queries = np.array([-0.3, 0.2, 0.8])
    before = model.predict(records, queries)
    path = tmp_path / "weights.json"
    model.save_json(path)
    restored = CausalInternalizationModel.from_json(path)
    after = restored.predict(records, queries)
    assert np.array_equal(before["prediction"], after["prediction"])
    assert np.array_equal(
        before["abstention_probability"], after["abstention_probability"]
    )
    again = restored.predict(records, queries)
    assert np.array_equal(after["prediction"], again["prediction"])


def test_inference_module_has_no_symbolic_solver_imports():
    path = Path("src/causal_rsi/drive/causal_internalize.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    forbidden = ("causal_rsi.reason", "causal_rsi.modify", "causal_rsi.ir")
    assert not any(name.startswith(forbidden) for name in imported)


def test_alternative_modes_are_deterministic_and_reload(tmp_path):
    for mode in ("local_linear", "local_cubic"):
        model = _model(12, prediction_mode=mode)
        model.w1 += 0.25
        records = np.repeat(_records(seed=6, mark_intervention=True)[:1], 2, axis=0)
        queries = np.array([-0.4, 0.6])
        before = model.predict(records, queries)
        path = tmp_path / f"{mode}.json"
        model.save_json(path)
        after = CausalInternalizationModel.from_json(path).predict(records, queries)
        assert np.array_equal(before["prediction"], after["prediction"])
        assert np.all(np.isfinite(before["prediction"]))


def test_counterfactual_visible_root_boundary():
    data = generate_dataset(1, seed=411, family="poly", direction="X2Y", with_intervention=True, intervention_grid="even")
    records = data["records"]
    query = 0.35
    exogenous = 0.17
    intervention = records[0, records[0, :, 2] == 1.0]
    coefficients = np.polyfit(intervention[:, 0], intervention[:, 1], 3)
    expected = float(np.polyval(coefficients, query)) + exogenous
    model = _model(17, prediction_mode="local_cubic")
    visible = model.counterfactual(
        records, np.array([query]), np.array([exogenous]), np.array([1.0])
    )
    assert visible["prediction"][0] == pytest.approx(expected, rel=0, abs=1e-3)
    assert visible["abstention_probability"][0] == 0.0

    hidden = model.counterfactual(
        records, np.array([query]), np.array([0.0]), np.array([0.0])
    )
    assert hidden["prediction"][0] == 0.0
    assert hidden["abstention_probability"][0] == 1.0

    no_mechanism = records.copy()
    no_mechanism[:, :, 2] = 0.0
    unsupported = model.counterfactual(
        no_mechanism, np.array([query]), np.array([exogenous]), np.array([1.0])
    )
    assert unsupported["abstention_probability"][0] == 1.0


def test_counterfactual_rejects_bad_visibility_inputs():
    records = generate_dataset(1, seed=412, family="poly", direction="X2Y", with_intervention=True, intervention_grid="even")["records"]
    model = _model(17, prediction_mode="local_cubic")
    with pytest.raises(ValueError):
        model.counterfactual(records, np.array([0.0]), np.array([0.0, 1.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        model.counterfactual(records, np.array([0.0]), np.array([0.0]), np.array([2.0]))


def test_multi_structure_dataset_shapes_and_absention():
    for structure in ("direct", "chain", "fork", "collider"):
        support = generate_structure_dataset(5, structure=structure, seed=801, with_intervention=True)
        assert support["records"].shape == (5, 12, 3)
        assert np.all(support["records"][:, :4, 2] == 0.0)
        assert np.all(support["records"][:, 4:, 2] == 1.0)
        assert np.all(support["abstain"] == 0.0)
        abstain = generate_structure_dataset(5, structure=structure, seed=802, with_intervention=False)
        assert np.all(abstain["records"][:, :, 2] == 0.0)
        assert np.all(abstain["abstain"] == 1.0)


def test_training_step_changes_parameters_and_loss_is_finite():
    model = _model(11)
    data = generate_mixed_training(64, seed=101)
    before = model._digest()
    history = model.train(data, epochs=2, batch_size=32, learning_rate=0.003, seed=13)
    assert len(history) == 2
    assert all(np.isfinite(loss) for loss in history)
    assert model._digest() != before


def test_dataset_shapes_and_abstention_balance():
    train = generate_mixed_training(80, seed=202)
    assert train["records"].shape == (80, 12, 3)
    assert train["queries"].shape == (80,)
    assert train["targets"].shape == (80,)
    assert train["abstain"].shape == (80,)
    assert set(np.unique(train["abstain"])) == {0.0, 1.0}
    hold = generate_dataset(50, seed=303, family="tanh", direction="X2Y", with_intervention=True)
    assert hold["records"].shape == (50, 12, 3)
    assert np.all(hold["abstain"] == 0.0)


def test_invalid_inputs_are_rejected():
    model = _model()
    with pytest.raises(ValueError):
        model.predict(np.zeros((2, 11, 3)), np.zeros(2))
    with pytest.raises(ValueError):
        model.predict(np.zeros((2, 12, 2)), np.zeros(2))
    with pytest.raises(ValueError):
        model.predict(np.zeros((2, 12, 3)), np.zeros(1))
    with pytest.raises(ValueError):
        CausalInternalizationModel(hidden_dim=0)
