"""C1c 三变量结构环境；对外只暴露投影记录和目标真值。"""
from __future__ import annotations

import numpy as np

STRUCTURES = ("direct", "chain", "fork", "collider")


def _params(rng, structure):
    sign = lambda: 1.0 if rng.random() < 0.5 else -1.0
    return {
        "a": rng.uniform(0.5, 1.5) * sign(),
        "b": rng.uniform(0.5, 1.5) * sign(),
        "y0": rng.uniform(-0.2, 0.2),
        "z0": rng.uniform(-0.2, 0.2),
    }


def _observe(rng, structure, p):
    x = rng.uniform(-1.0, 1.0)
    if structure == "direct":
        y = p["a"] * x + p["y0"] + rng.normal(0.0, 0.02)
    elif structure == "chain":
        z = p["a"] * x + p["z0"] + rng.normal(0.0, 0.02)
        y = p["b"] * z + p["y0"] + rng.normal(0.0, 0.02)
    elif structure == "fork":
        z = rng.uniform(-1.0, 1.0)
        x = p["a"] * z + rng.normal(0.0, 0.02)
        y = p["b"] * z + p["y0"] + rng.normal(0.0, 0.02)
    else:
        y = rng.uniform(-1.0, 1.0) + p["y0"]
        z = p["a"] * x + p["b"] * y + rng.normal(0.0, 0.02)
    return x, y


def _intervene(structure, x, p):
    if structure == "direct":
        return p["a"] * x + p["y0"]
    if structure == "chain":
        z = p["a"] * x + p["z0"]
        return p["b"] * z + p["y0"]
    if structure == "fork":
        return p["y0"]
    return p["y0"]


def _target(structure, q, p):
    if structure == "direct":
        return p["a"] * q + p["y0"]
    if structure == "chain":
        return p["a"] * p["b"] * q + p["b"] * p["z0"] + p["y0"]
    return p["y0"]


def generate_structure_dataset(n, *, structure, seed, with_intervention=True):
    if structure not in STRUCTURES:
        raise ValueError("未知 structure")
    rng = np.random.default_rng(seed)
    records = np.zeros((n, 12, 3), dtype=np.float64)
    queries = rng.uniform(-0.9, 0.9, size=n)
    targets = np.zeros(n, dtype=np.float64)
    abstain = np.ones(n, dtype=np.float64)
    for index in range(n):
        p = _params(rng, structure)
        if with_intervention:
            observations = np.array([_observe(rng, structure, p) for _ in range(4)])
            grid = np.linspace(-1.0, 1.0, 8) + rng.normal(0.0, 0.01, size=8)
            interventions = np.column_stack((
                grid,
                np.array([_intervene(structure, value, p) for value in grid]),
                np.ones(8),
            ))
            task = np.concatenate((
                np.column_stack((observations, np.zeros(4))),
                interventions,
            ), axis=0)
            records[index] = task
            targets[index] = _target(structure, queries[index], p)
            abstain[index] = 0.0
        else:
            observations = np.array([_observe(rng, structure, p) for _ in range(12)])
            records[index, :, :2] = observations
            records[index, :, 2] = 0.0
    return {
        "records": records,
        "queries": queries,
        "targets": targets,
        "abstain": abstain,
        "structure": structure,
    }


__all__ = ["STRUCTURES", "generate_structure_dataset"]
