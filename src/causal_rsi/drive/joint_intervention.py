"""C2d：联合干预（x1,x2）线性+双线性交互的贝叶斯模型与主动选择。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KINDS = ("Q1", "Q2", "Q12")


def sequential_candidates(values):
    """顺序单变量候选：只允许 (x1,0) 或 (0,x2)。"""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    pairs = [(float(v), 0.0) for v in vals] + [(0.0, float(v)) for v in vals]
    return np.asarray(pairs, dtype=np.float64)


def joint_candidates(values):
    """联合候选：允许任意 (x1,x2) 组合。"""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    return np.asarray([(float(a), float(b)) for a in vals for b in vals], dtype=np.float64)


class JointLinearLearner:
    """特征 φ(x1,x2)=[1,x1,x2,x1·x2] 的贝叶斯线性回归；支持联合动作方差下降选择。"""

    def __init__(self, *, prior_precision: float = 1.0, noise_variance: float = 0.0004):
        if prior_precision <= 0 or noise_variance <= 0:
            raise ValueError("先验精度和噪声方差必须为正")
        self.prior_precision = float(prior_precision)
        self.noise_variance = float(noise_variance)
        self._pairs = np.empty((0, 2), dtype=np.float64)
        self._y = np.empty(0, dtype=np.float64)
        self._refresh()

    @staticmethod
    def _design(pairs):
        x = np.asarray(pairs, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != 2:
            raise ValueError("pairs 必须是 (n,2)")
        return np.stack((np.ones(len(x)), x[:, 0], x[:, 1], x[:, 0] * x[:, 1]), axis=1)

    def _refresh(self):
        phi = self._design(self._pairs)
        precision = phi.T @ phi + self.prior_precision * np.eye(4)
        self._covariance = np.linalg.inv(precision)
        self._coefficients = self._covariance @ (phi.T @ self._y) if len(self._y) else np.zeros(4)

    def fit(self, pairs, y):
        pairs = np.asarray(pairs, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(y) == 0 or pairs.shape[0] != len(y):
            raise ValueError("pairs/y 必须非空等长")
        if not np.all(np.isfinite(pairs)) or not np.all(np.isfinite(y)):
            raise ValueError("pairs/y 不得含非有限值")
        self._pairs = pairs.copy()
        self._y = y.copy()
        self._refresh()
        return self

    def update(self, pair, y):
        pair = np.asarray(pair, dtype=np.float64).reshape(-1)
        if pair.shape != (2,) or not np.all(np.isfinite(pair)):
            raise ValueError("pair 必须是有限二维向量")
        if type(y) not in (float, int, np.floating) or not np.isfinite(y):
            raise ValueError("y 必须是有限标量")
        self._pairs = np.vstack((self._pairs, pair))
        self._y = np.append(self._y, float(y))
        self._refresh()

    def target_features(self, kind, q):
        if kind not in KINDS:
            raise ValueError(f"未知目标类型: {kind!r}")
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        if len(q) == 0 or not np.all(np.isfinite(q)):
            raise ValueError("查询必须非空且有限")
        one = np.ones_like(q)
        zero = np.zeros_like(q)
        if kind == "Q1":
            return np.stack((one, q, zero, zero), axis=1)
        if kind == "Q2":
            return np.stack((one, zero, q, zero), axis=1)
        return np.stack((one, q, q, q * q), axis=1)

    def predict_features(self, features):
        features = np.asarray(features, dtype=np.float64)
        return features @ self._coefficients

    def predictive_variance(self, features):
        features = np.asarray(features, dtype=np.float64)
        return self.noise_variance + np.einsum("ni,ij,nj->n", features, self._covariance, features)

    def predictive_variance_after(self, pair, features):
        features = np.asarray(features, dtype=np.float64)
        phi = self._design(pair)[0]
        denom = 1.0 + phi @ self._covariance @ phi
        cov = self._covariance - np.outer(self._covariance @ phi, phi @ self._covariance) / denom
        return self.noise_variance + np.einsum("ni,ij,nj->n", features, cov, features)

    def choose_next(self, candidates, target_features_list):
        candidates = np.asarray(candidates, dtype=np.float64)
        if candidates.ndim != 2 or candidates.shape[1] != 2 or len(candidates) == 0:
            raise ValueError("候选动作必须是非空 (n,2)")
        if not target_features_list:
            raise ValueError("目标列表不能为空")
        obs = set(map(tuple, np.round(self._pairs, 12).tolist()))
        best = None
        for pair in candidates:
            key = tuple(np.round(pair, 12).tolist())
            if key in obs:
                continue
            score = 0.0
            for F in target_features_list:
                F = np.asarray(F, dtype=np.float64)
                score += float(np.sum(self.predictive_variance(F))) - float(np.sum(self.predictive_variance_after(pair, F)))
            if best is None or score > best[1]:
                best = (pair, score)
        if best is None:
            raise ValueError("没有未观测候选动作")
        return {"pair": [float(best[0][0]), float(best[0][1])], "score": float(best[1])}

    def save_json(self, path):
        payload = {
            "schema": "causal-rsi-0631-c2d-joint-v1",
            "prior_precision": self.prior_precision,
            "noise_variance": self.noise_variance,
            "pairs": self._pairs.tolist(),
            "y": self._y.tolist(),
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
                              encoding="utf-8")

    @classmethod
    def from_json(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != "causal-rsi-0631-c2d-joint-v1":
            raise ValueError("未知模型 schema")
        model = cls(prior_precision=float(payload["prior_precision"]),
                    noise_variance=float(payload["noise_variance"]))
        model.fit(payload["pairs"], payload["y"])
        return model


__all__ = ["JointLinearLearner", "KINDS"]
