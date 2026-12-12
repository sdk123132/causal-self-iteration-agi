"""C2a：贝叶斯三次机制后验与目标方差驱动的主动查询选择。"""
from __future__ import annotations

import numpy as np


class ActiveCausalLearner:
    """小型贝叶斯机制后验；内部不确定性驱动下一条合法干预。"""

    def __init__(self, *, prior_precision: float = 1.0, noise_variance: float = 0.0004):
        if prior_precision <= 0 or noise_variance <= 0:
            raise ValueError("先验精度和噪声方差必须为正")
        self.prior_precision = float(prior_precision)
        self.noise_variance = float(noise_variance)
        self._x = np.empty(0, dtype=np.float64)
        self._y = np.empty(0, dtype=np.float64)
        self._refresh()

    @staticmethod
    def _basis(values):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim == 0:
            x = x[None]
        return np.stack((np.ones_like(x), x, x**2, x**3), axis=1)

    def _refresh(self):
        design = self._basis(self._x)
        precision = design.T @ design + self.prior_precision * np.eye(4)
        self._precision = precision
        self._covariance = np.linalg.inv(precision)
        self._coefficients = self._covariance @ (design.T @ self._y) if len(self._y) else np.zeros(4)

    def fit(self, x, y):
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if x.shape != y.shape or len(x) == 0:
            raise ValueError("x/y 必须是非空等长向量")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("x/y 不得含非有限值")
        self._x = x.copy()
        self._y = y.copy()
        self._refresh()

    def update(self, x, y):
        if type(x) not in (float, int, np.floating) or not np.isfinite(x):
            raise ValueError("x 必须是有限标量")
        if type(y) not in (float, int, np.floating) or not np.isfinite(y):
            raise ValueError("y 必须是有限标量")
        self._x = np.append(self._x, float(x))
        self._y = np.append(self._y, float(y))
        self._refresh()

    def predict(self, queries):
        queries = np.asarray(queries, dtype=np.float64).reshape(-1)
        if len(self._x) == 0:
            raise ValueError("尚未 fit")
        predictions = []
        design_x = self._basis(self._x)
        for query in queries:
            weights = np.exp(-0.5 * ((self._x - query) / 0.25) ** 2)
            weighted = design_x * weights[:, None]
            normal = design_x.T @ weighted + 1e-6 * np.eye(4)
            rhs = weighted.T @ self._y
            coefficients = np.linalg.solve(normal, rhs)
            predictions.append(float((self._basis(query) @ coefficients)[0]))
        return np.asarray(predictions, dtype=np.float64)

    def predictive_variance(self, queries):
        design = self._basis(queries)
        return self.noise_variance + np.einsum(
            "ni,ij,nj->n", design, self._covariance, design
        )

    def predictive_variance_after(self, candidate, queries):
        design = self._basis(queries)
        phi = self._basis(candidate)[0]
        denominator = 1.0 + phi @ self._covariance @ phi
        updated_covariance = self._covariance - np.outer(
            self._covariance @ phi, phi @ self._covariance
        ) / denominator
        return self.noise_variance + np.einsum(
            "ni,ij,nj->n", design, updated_covariance, design
        )

    def choose_next(self, candidates, target_queries):
        candidates = np.asarray(candidates, dtype=np.float64).reshape(-1)
        target_queries = np.asarray(target_queries, dtype=np.float64).reshape(-1)
        if len(candidates) == 0:
            raise ValueError("候选动作不能为空")
        if len(target_queries) == 0 or not np.all(np.isfinite(target_queries)):
            raise ValueError("目标查询必须非空且有限")
        observed = set(np.round(self._x, 12).tolist())
        available = [value for value in candidates if round(float(value), 12) not in observed]
        if not available:
            raise ValueError("没有未观测候选动作")
        scores = []
        current_variance = float(np.sum(self.predictive_variance(target_queries)))
        for value in available:
            after_variance = float(np.sum(self.predictive_variance_after(value, target_queries)))
            scores.append(current_variance - after_variance)
        return float(available[int(np.argmax(scores))])

    def save_json(self, path):
        import json
        from pathlib import Path
        Path(path).write_text(json.dumps({
            "schema": "causal-rsi-0620-active-causal-v1",
            "prior_precision": self.prior_precision,
            "noise_variance": self.noise_variance,
            "x": self._x.tolist(),
            "y": self._y.tolist(),
        }, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path):
        import json
        from pathlib import Path
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != "causal-rsi-0620-active-causal-v1":
            raise ValueError("未知模型 schema")
        model = cls(
            prior_precision=float(payload["prior_precision"]),
            noise_variance=float(payload["noise_variance"]),
        )
        model.fit(payload["x"], payload["y"])
        return model


__all__ = ["ActiveCausalLearner"]
