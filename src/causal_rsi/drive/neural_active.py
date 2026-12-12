"""C2'：C1 冻结神经权重 + 候选机制族后验 + 委员会分歧驱动的主动实验（第一步）。"""
from __future__ import annotations

import numpy as np

from .causal_internalize import CausalInternalizationModel

FAMILIES = ("linear", "quadratic", "cubic", "tanh", "constant")
TANH_GRID = np.linspace(0.5, 4.0, 36)


def _fit_family(family, x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if family == "constant":
        c = float(np.mean(y))
        pred = np.full_like(y, c)
        params = (c,)
    elif family == "linear":
        coef = np.polyfit(x, y, 1)
        pred = np.polyval(coef, x)
        params = tuple(coef)
    elif family == "quadratic":
        coef = np.polyfit(x, y, 2)
        pred = np.polyval(coef, x)
        params = tuple(coef)
    elif family == "cubic":
        coef = np.polyfit(x, y, 3)
        pred = np.polyval(coef, x)
        params = tuple(coef)
    elif family == "tanh":
        best = None
        for k in TANH_GRID:
            design = np.stack((np.tanh(k * x), np.ones_like(x)), axis=1)
            sol, *_ = np.linalg.lstsq(design, y, rcond=None)
            resid = y - design @ sol
            rss = float(resid @ resid)
            if best is None or rss < best[0]:
                best = (rss, float(sol[0]), float(k), float(sol[1]))
        params = (best[1], best[2], best[3])
        pred = params[0] * np.tanh(params[1] * x) + params[2]
    else:
        raise ValueError(f"未知机制族: {family!r}")
    resid = y - pred
    return {"family": family, "params": params, "rss": float(resid @ resid)}


def _family_predict(family_fit, q):
    q = np.asarray(q, dtype=np.float64)
    fam = family_fit["family"]
    p = family_fit["params"]
    if fam == "constant":
        return np.full(q.shape, p[0])
    if fam == "linear":
        return np.polyval(p, q)
    if fam == "quadratic" or fam == "cubic":
        return np.polyval(p, q)
    return p[0] * np.tanh(p[1] * q) + p[2]


class VariableBelief:
    """一个干预变量的 12 行合法记录、C1 冻结模型曲线与候选机制族后验。"""

    def __init__(self, model: CausalInternalizationModel, *, noise_variance=0.0004, temperature=None,
                 grid_points=25, families=None, use_curve=False):
        self.model = model
        self.noise_variance = float(noise_variance)
        self.temperature = float(temperature if temperature is not None else max(4.0 * noise_variance, 1e-6))
        self.grid = np.linspace(-1.0, 1.0, int(grid_points))
        self.families = tuple(families) if families is not None else FAMILIES
        if not self.families or any(f not in FAMILIES for f in self.families):
            raise ValueError("families 必须是非空的已知机制族子集")
        self.use_curve = bool(use_curve)
        self.obs_x = np.empty(0)
        self.obs_y = np.empty(0)
        self.int_x = []
        self.int_y = []

    def set_observations(self, x, y):
        self.obs_x = np.asarray(x, dtype=np.float64).reshape(-1)
        self.obs_y = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(self.obs_x) != len(self.obs_y) or len(self.obs_x) == 0:
            raise ValueError("观测必须非空等长")

    def add_intervention(self, x, y):
        if not np.isfinite(x) or not np.isfinite(y):
            raise ValueError("干预记录必须有限")
        self.int_x.append(float(x))
        self.int_y.append(float(y))

    def records(self):
        rows = np.zeros((12, 3), dtype=np.float64)
        rows[: len(self.obs_x), 0] = self.obs_x[:12]
        rows[: len(self.obs_y), 1] = self.obs_y[:12]
        filled = 0
        for x, y in zip(self.int_x[:8], self.int_y[:8]):
            rows[4 + filled, 0] = x
            rows[4 + filled, 1] = y
            rows[4 + filled, 2] = 1.0
            filled += 1
        # 未填的干预槽用最后一条观测填充（flag=0），避免伪造 (0,0)
        for j in range(4 + filled, 12):
            rows[j, 0] = rows[len(self.obs_x) - 1, 0]
            rows[j, 1] = rows[len(self.obs_y) - 1, 1]
            rows[j, 2] = 0.0
        return rows[None, :, :]

    def c1_curve(self):
        rec = self.records()
        rep = np.repeat(rec, len(self.grid), axis=0)
        out = self.model.predict(rep, self.grid)
        return np.asarray(out["prediction"], dtype=np.float64)

    def fits(self):
        if self.use_curve:
            x = self.grid
            y = self.c1_curve()
        else:
            x = np.concatenate((self.obs_x, np.asarray(self.int_x, dtype=np.float64)))
            y = np.concatenate((self.obs_y, np.asarray(self.int_y, dtype=np.float64)))
        return [_fit_family(f, x, y) for f in self.families]

    def _n_points(self):
        if self.use_curve:
            return float(len(self.grid))
        return float(len(self.obs_x) + len(self.int_x))

    def posterior(self):
        fits = self.fits()
        rss = np.array([f["rss"] for f in fits])
        k = np.array([{"constant": 1, "linear": 2, "quadratic": 3, "tanh": 3, "cubic": 4}[f["family"]] for f in fits], dtype=float)
        n = max(self._n_points(), 2.0)
        logits = -(rss / (2.0 * self.temperature) + 0.5 * k * np.log(n))
        logits -= logits.max()
        p = np.exp(logits)
        return p / p.sum()

    def predict(self, queries):
        q = np.asarray(queries, dtype=np.float64).reshape(-1)
        rec = self.records()
        rep = np.repeat(rec, len(q), axis=0)
        out = self.model.predict(rep, q)
        return np.asarray(out["prediction"], dtype=np.float64), np.asarray(out["abstention_probability"], dtype=np.float64)

    def abstain(self, threshold=0.6):
        return float(np.max(self.posterior())) < float(threshold)

    def disagreement(self, value):
        """候选族在当前点预测的加权方差（委员会分歧），用于主动选点。"""
        p = self.posterior()
        fits = self.fits()
        preds = np.array([_family_predict(f, value) for f in fits], dtype=np.float64)
        mean = float(np.sum(p * preds))
        return float(np.sum(p * (preds - mean) ** 2))


__all__ = ["VariableBelief", "FAMILIES", "_fit_family", "_family_predict"]
