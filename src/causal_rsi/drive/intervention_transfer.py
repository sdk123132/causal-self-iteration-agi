"""D-0a：干预条件化 vs 纯观测的联合 do 迁移（岭回归基展开）。"""
from __future__ import annotations

import numpy as np

FAMILIES = ("linear", "cubic", "tanh", "constant")


def sample_family(rng):
    name = FAMILIES[int(rng.integers(len(FAMILIES)))]
    sign = lambda: 1.0 if rng.random() < 0.5 else -1.0
    a = rng.uniform(0.5, 2.0) * sign()
    c = rng.uniform(-0.2, 0.2)
    if name == "linear":
        fn = lambda x: a * np.asarray(x) + c
    elif name == "cubic":
        b = rng.uniform(0.6, 2.0) * sign()
        fn = lambda x: a * np.asarray(x) + c + b * np.asarray(x) ** 3
    elif name == "tanh":
        k = rng.uniform(1.5, 3.5)
        fn = lambda x: a * np.tanh(k * np.asarray(x)) + c
    else:
        fn = lambda x: np.full(np.shape(x), c)
    return name, fn


def passive_data(f1, f2, rng, n=24, noise=0.02):
    x1 = rng.uniform(-2.0, 2.0, n)
    x2 = 0.8 * x1 + rng.normal(0.0, 0.1, n)
    y = f1(x1) + f2(x2) + rng.normal(0.0, noise, n)
    return x1, x2, y


def design_obs(x1, x2):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    cols = [np.ones_like(x1)]
    for x in (x1, x2):
        for p in (1, 2, 3):
            cols.append(x ** p)
    return np.stack(cols, axis=1)


def design_inter(x1, x2, m1, m2):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    m1 = np.asarray(m1, dtype=float)
    m2 = np.asarray(m2, dtype=float)
    cols = [np.ones_like(x1)]
    for x, m in ((x1, m1), (x2, m2)):
        for p in (1, 2, 3):
            cols.append(m * x ** p)
    return np.stack(cols, axis=1)


def ridge_fit(D, y, lam=1e-6):
    D = np.asarray(D, dtype=float)
    y = np.asarray(y, dtype=float)
    A = D.T @ D + lam * np.eye(D.shape[1])
    return np.linalg.solve(A, D.T @ y)


def build_intervention_data(f1, f2, vals1, vals2, rng, noise=0.02, n_obs=4):
    """每变量给 len(vals) 条干预 + n_obs 条自然观测；返回 x1,x2,m1,m2,y。"""
    xs1, xs2, m1, m2, ys = [], [], [], [], []
    for q in vals1:
        xs1.append(float(q)); xs2.append(0.0); m1.append(1.0); m2.append(0.0)
        ys.append(float(f1(np.array([q]))[0]) + rng.normal(0, noise))
    for q in vals2:
        xs1.append(0.0); xs2.append(float(q)); m1.append(0.0); m2.append(1.0)
        ys.append(float(f2(np.array([q]))[0]) + rng.normal(0, noise))
    ox1 = rng.uniform(-2.0, 2.0, n_obs)
    ox2 = 0.8 * ox1 + rng.normal(0.0, 0.1, n_obs)
    for a, b in zip(ox1, ox2):
        xs1.append(float(a)); xs2.append(float(b)); m1.append(0.0); m2.append(0.0)
        ys.append(float(f1(np.array([a]))[0] + f2(np.array([b]))[0]) + rng.normal(0, noise))
    return (np.asarray(xs1), np.asarray(xs2), np.asarray(m1), np.asarray(m2), np.asarray(ys))


def predict_do(w_inter, q1, q2):
    D = design_inter(q1, q2, np.ones_like(q1), np.ones_like(q1))
    return D @ w_inter


def predict_obs(w_obs, q1, q2):
    return design_obs(q1, q2) @ w_obs


def fit_intervention(x1, x2, m1, m2, y, lam=1e-6):
    return ridge_fit(design_inter(x1, x2, m1, m2), y, lam=lam)


def fit_observation(x1, x2, y, lam=1e-6):
    return ridge_fit(design_obs(x1, x2), y, lam=lam)
