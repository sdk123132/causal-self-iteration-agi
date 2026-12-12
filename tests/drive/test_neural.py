"""M8-1：模型内生神经驱动的契约与可失败判别。"""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from causal_rsi.drive import EndogenousDriveModel, run_episode


def _model(seed=7, **kwargs):
    options = dict(
        obs_dim=4,
        action_count=4,
        hidden_dim=24,
        goal_dim=8,
        seed=seed,
        learning_rate=0.02,
        ema_momentum=0.2,
        epsilon=0.15,
        enabled=True,
    )
    options.update(kwargs)
    return EndogenousDriveModel(**options)


def _learnable(action):
    return np.eye(4, dtype=np.float64)[action]


def _noise(seed):
    rng = np.random.default_rng(seed)

    def environment(action):
        return rng.uniform(-1.0, 1.0, size=4)

    return environment


def _run(seed, environment, steps=160):
    model = _model(seed)
    return run_episode(
        model,
        np.zeros(4, dtype=np.float64),
        environment,
        max_steps=steps,
    )


def _window(records, start, stop):
    return float(np.mean([row["pre_error"] for row in records[start:stop]]))


def test_default_disabled_has_zero_environment_calls():
    calls = []

    def environment(action):
        calls.append(action)
        return _learnable(action)

    model = _model(enabled=False)
    result = run_episode(model, np.zeros(4), environment, max_steps=4)
    assert result["status"] == "disabled"
    assert result["environment_calls"] == 0
    assert result["records"] == []
    assert calls == []


def test_public_learning_interface_accepts_no_goal_or_reward():
    learn_params = inspect.signature(EndogenousDriveModel.learn).parameters
    run_params = inspect.signature(run_episode).parameters
    forbidden = {
        "goal", "goals", "reward", "external_reward", "intrinsic_reward",
        "score", "success", "truth",
    }
    assert forbidden.isdisjoint(learn_params)
    assert forbidden.isdisjoint(run_params)
    assert list(learn_params) == ["self", "next_observation"]
    assert list(run_params) == ["model", "initial_observation", "environment", "max_steps"]


def test_goal_is_internal_history_dependent_and_functional():
    first = _model(7)
    second = _model(7)
    observation = np.ones(4, dtype=np.float64)
    baseline = first.decide(observation)
    second._w_g += 0.5
    changed = second.decide(observation)
    assert not np.array_equal(baseline["goal"], changed["goal"])
    assert not np.array_equal(baseline["base_logits"], changed["base_logits"])
    assert not np.array_equal(baseline["logits"], changed["logits"])
    assert not np.array_equal(baseline["prediction"], changed["prediction"])

    trace = _run(7, _learnable, steps=4)
    goals = [np.asarray(row["goal"]) for row in trace["records"]]
    assert any(not np.array_equal(goals[0], goal) for goal in goals[1:])


def test_value_is_functional_in_action_logits():
    first = _model(7)
    second = _model(7)
    observation = np.zeros(4, dtype=np.float64)
    baseline = first.decide(observation)
    second._w_v += 0.5
    changed = second.decide(observation)
    assert np.array_equal(baseline["goal"], changed["goal"])
    assert not np.array_equal(baseline["values"], changed["values"])
    assert not np.array_equal(baseline["logits"], changed["logits"])


def test_intrinsic_reward_comes_from_model_error_history():
    trace = _run(7, _learnable, steps=4)
    rewards = [row["intrinsic_reward"] for row in trace["records"]]
    assert rewards[0] == 0.0
    assert any(value != 0.0 for value in rewards[1:])
    assert all(np.isfinite(value) for value in rewards)

    ema = None
    for row in trace["records"]:
        error = row["pre_error"]
        expected_reward = 0.0 if ema is None else ema - error
        ema = error if ema is None else 0.8 * ema + 0.2 * error
        assert row["intrinsic_reward"] == pytest.approx(expected_reward, rel=0, abs=1e-12)
        assert row["error_ema"] == pytest.approx(ema, rel=0, abs=1e-12)
        policy_probability = row["policy_probability"]
        behavior = 0.85 * policy_probability + 0.15 / 4
        assert row["behavior_probability"] == pytest.approx(behavior, rel=0, abs=1e-12)
        assert row["importance_weight"] == pytest.approx(
            policy_probability / behavior, rel=0, abs=1e-12
        )


def test_all_shared_components_update_and_stay_finite():
    model = _model(7)
    before = model.parameter_digests()
    result = run_episode(model, np.zeros(4), _learnable, max_steps=4)
    after = model.parameter_digests()
    assert set(before) == {"encoder", "goal", "world", "value", "policy"}
    assert all(before[name] != after[name] for name in before)
    assert result["environment_calls"] == 4
    for row in result["records"]:
        assert np.isfinite(row["pre_error"])
        assert np.isfinite(row["head_post_error"])
        assert np.isfinite(row["post_error"])
        assert row["head_post_error"] <= row["pre_error"] + 1e-12
        assert np.all(np.isfinite(row["goal"]))


def test_budget_and_reproducibility():
    first = _run(11, _learnable, steps=8)
    second = _run(11, _learnable, steps=8)
    assert first["environment_calls"] == 8
    assert len(first["records"]) == 8
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_invalid_or_nonfinite_observations_are_rejected():
    model = _model(7)
    with pytest.raises(ValueError):
        model.decide(np.zeros(3))
    with pytest.raises(ValueError):
        model.decide(np.array([0.0, 0.0, np.nan, 0.0]))
    model = _model(7)
    model.decide(np.zeros(4))
    with pytest.raises(ValueError):
        model.learn(np.array([0.0, 0.0, np.inf, 0.0]))


@pytest.mark.parametrize("seed", [7, 19])
def test_learning_progress_discriminates_learnable_from_noise(seed):
    learnable = _run(seed, _learnable)
    noise = _run(seed, _noise(seed + 10000))
    early = _window(learnable["records"], 0, 32)
    late = _window(learnable["records"], -32, None)
    noise_late = _window(noise["records"], -32, None)
    assert late < 0.70 * early
    assert late < noise_late


def _mixed_environment(seed):
    rng = np.random.default_rng(seed + 20000)

    def environment(action):
        draw = rng.uniform(-1.0, 1.0, size=4)
        return np.eye(4, dtype=np.float64)[2] if action == 2 else draw

    return environment


def _heldout_action2_mse(model):
    observations = (
        np.array([0.25, -0.5, 0.75, 1.0]),
        np.array([-1.0, 0.5, 0.25, -0.75]),
        np.array([1.0, 1.0, -1.0, -1.0]),
    )
    target = np.eye(4, dtype=np.float64)[2]
    return float(np.mean([
        np.mean((model.world_prediction(observation, 2) - target) ** 2)
        for observation in observations
    ]))


def test_policy_modes_share_initial_parameters_and_fixed_cycle():
    models = [_model(23, policy_mode=mode) for mode in ("intrinsic", "random", "fixed")]
    digests = [model.parameter_digests() for model in models]
    assert digests[0] == digests[1] == digests[2]
    fixed = run_episode(models[2], np.zeros(4), _mixed_environment(23), max_steps=6)
    assert [row["action"] for row in fixed["records"]] == [0, 1, 2, 3, 0, 1]
    for row in fixed["records"]:
        assert row["behavior_probability"] == 1.0
        assert row["importance_weight"] == pytest.approx(
            row["policy_probability"], rel=0, abs=1e-12
        )


def test_random_mode_has_uniform_behavior_and_corrected_weight():
    result = run_episode(
        _model(23, policy_mode="random"), np.zeros(4), _mixed_environment(23), max_steps=12
    )
    changed_model = _model(23, policy_mode="random")
    changed_model._w_v[:, 0] += 100.0
    changed_model._w_p[:, 0] += 100.0
    changed = run_episode(changed_model, np.zeros(4), _mixed_environment(23), max_steps=12)
    assert [row["action"] for row in result["records"]] == [
        row["action"] for row in changed["records"]
    ]
    for row in result["records"]:
        assert row["behavior_probability"] == 0.25
        assert row["importance_weight"] == pytest.approx(
            4 * row["policy_probability"], rel=0, abs=1e-12
        )


def test_world_prediction_is_pure_and_does_not_consume_future_randomness():
    first = _model(23)
    second = _model(23)
    run_episode(first, np.zeros(4), _learnable, max_steps=4)
    run_episode(second, np.zeros(4), _learnable, max_steps=4)
    before = first.parameter_digests()
    hidden = first._hidden.copy()
    observation = np.array([0.25, -0.5, 0.75, 1.0])
    prediction = first.world_prediction(observation, 2)
    assert prediction.shape == (4,)
    assert np.array_equal(prediction, first.world_prediction(observation, 2))
    assert first.parameter_digests() == before
    assert np.array_equal(first._hidden, hidden)
    next_with_eval = first.decide(np.zeros(4))
    next_without_eval = second.decide(np.zeros(4))
    assert next_with_eval["action"] == next_without_eval["action"]
    assert np.array_equal(next_with_eval["logits"], next_without_eval["logits"])


@pytest.mark.parametrize("seed", [23, 31])
def test_intrinsic_policy_outlearns_fixed_and_random(seed):
    results = {}
    for mode in ("intrinsic", "random", "fixed"):
        model = _model(seed, policy_mode=mode)
        trace = run_episode(model, np.zeros(4), _mixed_environment(seed), max_steps=160)
        results[mode] = {
            "count": sum(row["action"] == 2 for row in trace["records"]),
            "mse": _heldout_action2_mse(model),
        }
    assert results["intrinsic"]["count"] > results["fixed"]["count"]
    assert results["intrinsic"]["count"] > results["random"]["count"]
    assert results["intrinsic"]["mse"] < results["fixed"]["mse"]
    assert results["intrinsic"]["mse"] < results["random"]["mse"]
