"""C1a 合成二变量因果世界；只产生合法经历和独立参考值。"""
from __future__ import annotations

import numpy as np


def _parameters(rng, family):
    if family == "poly":
        a = rng.uniform(0.5, 2.0) * (1.0 if rng.random() < 0.5 else -1.0)
        return np.array([a, rng.uniform(-0.2, 0.2), rng.uniform(-0.3, 0.3)])
    if family == "tanh":
        a = rng.uniform(0.7, 1.8) * (1.0 if rng.random() < 0.5 else -1.0)
        return np.array([a, rng.uniform(0.8, 2.0), rng.uniform(-0.2, 0.2)])
    raise ValueError(f"未知 family: {family}")


def _mechanism(values, family, parameters):
    if family == "poly":
        a, b, c = parameters
        return a * values + b + c * values**3
    if family == "tanh":
        a, k, b = parameters
        return a * np.tanh(k * values) + b
    raise ValueError(f"未知 family: {family}")


def _observation_records(rng, mechanism, direction, count):
    noise = rng.normal(0.0, 0.02, size=count)
    u = rng.normal(0.0, 0.5, size=count)
    if direction == "X2Y":
        x = u + noise
        y = mechanism(x) + 2.0 * u + rng.normal(0.0, 0.02, size=count)
    else:
        y = u
        x = mechanism(y) + 2.0 * u + noise
    records = np.zeros((count, 3), dtype=np.float64)
    records[:, 0] = x
    records[:, 1] = y
    return records


def generate_dataset(n, *, seed, family, direction, with_intervention, intervention_grid="random"):
    """生成 n 个任务；intervention_grid=random 复现旧实验，even 用于 C1a-2。"""
    if type(n) is not int or n <= 0:
        raise ValueError("n 必须是正整数")
    if direction not in {"X2Y", "Y2X", "MIX"}:
        raise ValueError("未知 direction")
    if intervention_grid not in {"random", "even"}:
        raise ValueError("未知 intervention_grid")
    rng = np.random.default_rng(seed)
    records = np.zeros((n, 12, 3), dtype=np.float64)
    queries = rng.uniform(-0.9, 0.9, size=n)
    targets = np.zeros(n, dtype=np.float64)
    abstain = np.ones(n, dtype=np.float64)
    for index in range(n):
        task_direction = direction
        if direction == "MIX":
            task_direction = "X2Y" if rng.random() < 0.5 else "Y2X"
        parameters = _parameters(rng, family)
        mechanism = lambda values, f=family, p=parameters: _mechanism(values, f, p)
        if with_intervention:
            observation = _observation_records(rng, mechanism, task_direction, 4)
            if intervention_grid == "even":
                intervention_x = np.linspace(-1.0, 1.0, 8) + rng.normal(0.0, 0.01, size=8)
            else:
                intervention_x = rng.uniform(-1.0, 1.0, size=8)
            if task_direction == "X2Y":
                intervention_y = mechanism(intervention_x) + rng.normal(0.0, 0.02, size=8)
            else:
                intervention_y = np.zeros(8, dtype=np.float64)
            intervention = np.column_stack((
                intervention_x,
                intervention_y,
                np.ones(8, dtype=np.float64),
            ))
            task_records = np.concatenate((observation, intervention), axis=0)
            order = rng.permutation(12)
            records[index] = task_records[order]
            targets[index] = (
                float(mechanism(np.array([queries[index]]))[0])
                if task_direction == "X2Y"
                else 0.0
            )
            abstain[index] = 0.0
        else:
            records[index] = _observation_records(
                rng, mechanism, task_direction, 12
            )
            abstain[index] = 1.0
    return {
        "records": records,
        "queries": queries,
        "targets": targets,
        "abstain": abstain,
    }


def generate_mixed_training(n, *, seed, intervention_grid="random"):
    """一半 X2Y 有干预，一半仅观测弃权；训练方向只含 X2Y。"""
    if type(n) is not int or n <= 0 or n % 2:
        raise ValueError("n 必须是正偶数")
    support = generate_dataset(
        n // 2, seed=seed, family="poly", direction="X2Y", with_intervention=True,
        intervention_grid=intervention_grid,
    )
    abstain = generate_dataset(
        n - n // 2, seed=seed + 1, family="poly", direction="MIX", with_intervention=False
    )
    return {
        key: np.concatenate((support[key], abstain[key]), axis=0)
        for key in ("records", "queries", "targets", "abstain")
    }


__all__ = ["generate_dataset", "generate_mixed_training"]
