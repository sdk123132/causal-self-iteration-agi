"""C2c：多变量（默认 3 个干预变量）效应证据选择与目标方差下降。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .active_causal import ActiveCausalLearner

DEFAULT_VARIABLES = ("X0", "X1", "X2")


def fixed_sequence(targets=None):
    """冻结的固定对照序列；按预注册不使用目标（参数仅为变异探针留接口）。"""
    del targets
    return FIXED_SEQUENCE_3


FIXED_SEQUENCE_3 = (
    ("X0", -0.9),
    ("X1", -0.54),
    ("X2", -0.18),
    ("X0", 0.18),
    ("X1", 0.54),
    ("X2", 0.9),
    ("X0", -0.72),
    ("X1", 0.36),
)


class MultiTargetActiveLearner:
    """每个干预变量一个三次贝叶斯后验；证据加权在合并候选上选择变量与取值。"""

    def __init__(self, variables=DEFAULT_VARIABLES, *, prior_precision: float = 1.0,
                 noise_variance: float = 0.0004):
        if prior_precision <= 0 or noise_variance <= 0:
            raise ValueError("先验精度和噪声方差必须为正")
        if not variables:
            raise ValueError("变量列表不能为空")
        self.variables = tuple(variables)
        self.prior_precision = float(prior_precision)
        self.noise_variance = float(noise_variance)
        self.learners = {
            v: ActiveCausalLearner(prior_precision=self.prior_precision, noise_variance=self.noise_variance)
            for v in self.variables
        }

    def _learner(self, variable):
        if variable not in self.learners:
            raise ValueError(f"未知干预变量: {variable!r}")
        return self.learners[variable]

    def fit(self, points, values):
        if set(points) != set(self.variables) or set(values) != set(self.variables):
            raise ValueError("points/values 必须覆盖全部变量")
        for v in self.variables:
            self.learners[v].fit(points[v], values[v])
        return self

    def effect_evidence(self, variable, *, cap=None):
        learner = self._learner(variable)
        x = np.asarray(learner._x, dtype=np.float64)
        y = np.asarray(learner._y, dtype=np.float64)
        if len(x) < 2:
            return 0.0
        x_mean = float(x.mean())
        sxx = float(np.sum((x - x_mean) ** 2))
        if sxx <= 0.0:
            return 0.0
        slope = float(np.sum((x - x_mean) * (y - y.mean())) / sxx)
        intercept = float(y.mean() - slope * x_mean)
        resid = y - (intercept + slope * x)
        sigma2 = max(float(np.sum(resid ** 2) / max(len(x) - 2, 1)), self.noise_variance)
        se = float(np.sqrt(sigma2 / sxx))
        t2 = float((slope / se) ** 2)
        return t2 if cap is None else min(t2, float(cap))

    def _validate(self, candidates, targets):
        if set(candidates) != set(self.variables) or set(targets) != set(self.variables):
            raise ValueError("candidates/targets 必须覆盖全部变量")
        for v in self.variables:
            if len(np.asarray(candidates[v]).reshape(-1)) == 0:
                raise ValueError("候选动作不能为空")
            q = np.asarray(targets[v], dtype=np.float64).reshape(-1)
            if len(q) == 0 or not np.all(np.isfinite(q)):
                raise ValueError("目标查询必须非空且有限")

    def _score_all(self, candidates, targets, weights, allowed=None):
        best = None
        n = 0
        for v in self.variables:
            if allowed is not None and v != allowed:
                continue
            learner = self.learners[v]
            q = np.asarray(targets[v], dtype=np.float64).reshape(-1)
            base = float(np.sum(learner.predictive_variance(q)))
            obs = set(np.round(learner._x, 12).tolist())
            for value in np.asarray(candidates[v], dtype=np.float64).reshape(-1):
                if round(float(value), 12) in obs:
                    continue
                score = (base - float(np.sum(learner.predictive_variance_after(value, q)))) * weights[v]
                n += 1
                if best is None or score > best[2]:
                    best = (v, float(value), score)
        if best is None:
            raise ValueError("没有未观测候选动作")
        return best, n

    def choose_next(self, candidates, targets):
        self._validate(candidates, targets)
        weights = {v: 1.0 for v in self.variables}
        best, n = self._score_all(candidates, targets, weights)
        return {"variable": best[0], "value": best[1], "score": best[2], "weights": weights, "n_candidates": n}

    def choose_next_evidence(self, candidates, targets, *, cap=25.0, min_support=3):
        self._validate(candidates, targets)
        if min_support < 0:
            raise ValueError("min_support 不能为负")
        weights = {v: 1.0 + min(self.effect_evidence(v), float(cap)) for v in self.variables}
        counts = {v: len(self.learners[v]._x) for v in self.variables}
        if any(c < min_support for c in counts.values()):
            allowed = min(self.variables, key=lambda v: (counts[v], self.variables.index(v)))
        else:
            allowed = None
        best, n = self._score_all(candidates, targets, weights, allowed=allowed)
        return {"variable": best[0], "value": best[1], "score": best[2], "weights": weights, "n_candidates": n}

    def update(self, variable, x, y):
        if variable not in self.learners:
            raise ValueError(f"未知干预变量: {variable!r}")
        if type(x) not in (float, int, np.floating) or not np.isfinite(x):
            raise ValueError("x 必须是有限标量")
        if type(y) not in (float, int, np.floating) or not np.isfinite(y):
            raise ValueError("y 必须是有限标量")
        self.learners[variable].update(float(x), float(y))

    def predict(self, variable, queries):
        if variable not in self.learners:
            raise ValueError(f"未知干预变量: {variable!r}")
        return self.learners[variable].predict(queries)

    def save_json(self, path):
        payload = {
            "schema": "causal-rsi-0629-c2c-multi-v1",
            "variables": list(self.variables),
            "prior_precision": self.prior_precision,
            "noise_variance": self.noise_variance,
            "data": {v: {"x": self.learners[v]._x.tolist(), "y": self.learners[v]._y.tolist()}
                     for v in self.variables},
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
                              encoding="utf-8")

    @classmethod
    def from_json(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != "causal-rsi-0629-c2c-multi-v1":
            raise ValueError("未知模型 schema")
        model = cls(payload["variables"], prior_precision=float(payload["prior_precision"]),
                    noise_variance=float(payload["noise_variance"]))
        model.fit(
            {v: payload["data"][v]["x"] for v in model.variables},
            {v: payload["data"][v]["y"] for v in model.variables},
        )
        return model


__all__ = ["MultiTargetActiveLearner", "DEFAULT_VARIABLES", "FIXED_SEQUENCE_3"]
