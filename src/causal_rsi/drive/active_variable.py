"""C2b：双变量（X/Z）双目标后验与合并候选上的方差下降主动选择。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .active_causal import ActiveCausalLearner

FIXED_SEQUENCE = (
    ("X", -0.9),
    ("Z", -0.54),
    ("X", -0.18),
    ("Z", 0.18),
    ("X", 0.54),
    ("Z", 0.9),
)


def fixed_sequence(target_x=None, target_z=None):
    """冻结的固定对照序列；按预注册不使用目标查询（参数仅为变异探针留接口）。"""
    del target_x, target_z
    return FIXED_SEQUENCE


class DualTargetActiveLearner:
    """两个独立的三次贝叶斯后验，按目标方差下降在合并候选上选择干预变量与取值。"""

    def __init__(self, *, prior_precision: float = 1.0, noise_variance: float = 0.0004):
        if prior_precision <= 0 or noise_variance <= 0:
            raise ValueError("先验精度和噪声方差必须为正")
        self.prior_precision = float(prior_precision)
        self.noise_variance = float(noise_variance)
        self.x_learner = ActiveCausalLearner(
            prior_precision=self.prior_precision, noise_variance=self.noise_variance
        )
        self.z_learner = ActiveCausalLearner(
            prior_precision=self.prior_precision, noise_variance=self.noise_variance
        )

    def fit(self, x_points, y_x, z_points, y_z):
        self.x_learner.fit(x_points, y_x)
        self.z_learner.fit(z_points, y_z)
        return self

    def _learner(self, variable):
        if variable == "X":
            return self.x_learner
        if variable == "Z":
            return self.z_learner
        raise ValueError(f"未知干预变量: {variable!r}")

    def choose_next(self, candidates_x, candidates_z, target_x, target_z):
        cx = np.asarray(candidates_x, dtype=np.float64).reshape(-1)
        cz = np.asarray(candidates_z, dtype=np.float64).reshape(-1)
        qx = np.asarray(target_x, dtype=np.float64).reshape(-1)
        qz = np.asarray(target_z, dtype=np.float64).reshape(-1)
        if len(cx) == 0 or len(cz) == 0:
            raise ValueError("候选动作不能为空")
        if len(qx) == 0 or len(qz) == 0 or not np.all(np.isfinite(qx)) or not np.all(np.isfinite(qz)):
            raise ValueError("目标查询必须非空且有限")

        x0 = float(np.sum(self.x_learner.predictive_variance(qx)))
        z0 = float(np.sum(self.z_learner.predictive_variance(qz)))
        obs_x = set(np.round(self.x_learner._x, 12).tolist())
        obs_z = set(np.round(self.z_learner._x, 12).tolist())
        best = None
        candidate_scores = []
        for value in cx:
            if round(float(value), 12) in obs_x:
                continue
            score = x0 - float(np.sum(self.x_learner.predictive_variance_after(value, qx)))
            candidate_scores.append(("X", float(value), score))
            if best is None or score > best[2]:
                best = ("X", float(value), score)
        for value in cz:
            if round(float(value), 12) in obs_z:
                continue
            score = z0 - float(np.sum(self.z_learner.predictive_variance_after(value, qz)))
            candidate_scores.append(("Z", float(value), score))
            if best is None or score > best[2]:
                best = ("Z", float(value), score)
        if best is None:
            raise ValueError("没有未观测候选动作")
        return {
            "variable": best[0],
            "value": best[1],
            "score": best[2],
            "n_candidates": len(candidate_scores),
        }

    def update(self, variable, x, y):
        if variable not in ("X", "Z"):
            raise ValueError(f"未知干预变量: {variable!r}")
        if type(x) not in (float, int, np.floating) or not np.isfinite(x):
            raise ValueError("x 必须是有限标量")
        if type(y) not in (float, int, np.floating) or not np.isfinite(y):
            raise ValueError("y 必须是有限标量")
        self._learner(variable).update(float(x), float(y))

    def predict(self, variable, queries):
        if variable not in ("X", "Z"):
            raise ValueError(f"未知干预变量: {variable!r}")
        return self._learner(variable).predict(queries)

    def effect_evidence(self, variable, *, cap=None):
        """该变量自身记录拟合直线的斜率 t 统计量平方；只用自身观测，不读真值。"""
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

    def choose_next_evidence(
        self,
        candidates_x,
        candidates_z,
        target_x,
        target_z,
        *,
        cap=25.0,
        min_support=3,
    ):
        """效应证据加权的合并候选选择；先补齐每个变量的最小支撑，再按加权方差下降选。"""
        cx = np.asarray(candidates_x, dtype=np.float64).reshape(-1)
        cz = np.asarray(candidates_z, dtype=np.float64).reshape(-1)
        qx = np.asarray(target_x, dtype=np.float64).reshape(-1)
        qz = np.asarray(target_z, dtype=np.float64).reshape(-1)
        if len(cx) == 0 or len(cz) == 0:
            raise ValueError("候选动作不能为空")
        if len(qx) == 0 or len(qz) == 0 or not np.all(np.isfinite(qx)) or not np.all(np.isfinite(qz)):
            raise ValueError("目标查询必须非空且有限")
        if min_support < 0:
            raise ValueError("min_support 不能为负")
        weights = {
            "X": 1.0 + min(self.effect_evidence("X"), float(cap)),
            "Z": 1.0 + min(self.effect_evidence("Z"), float(cap)),
        }
        nx = len(self.x_learner._x)
        nz = len(self.z_learner._x)
        if nx < min_support or nz < min_support:
            # 先补支撑最少者；相等时先 X
            allowed = "X" if nx <= nz else "Z"
        else:
            allowed = None
        x0 = float(np.sum(self.x_learner.predictive_variance(qx)))
        z0 = float(np.sum(self.z_learner.predictive_variance(qz)))
        obs_x = set(np.round(self.x_learner._x, 12).tolist())
        obs_z = set(np.round(self.z_learner._x, 12).tolist())
        best = None
        n_candidates = 0
        if allowed in (None, "X"):
            for value in cx:
                if round(float(value), 12) in obs_x:
                    continue
                score = (x0 - float(np.sum(self.x_learner.predictive_variance_after(value, qx)))) * weights["X"]
                n_candidates += 1
                if best is None or score > best[2]:
                    best = ("X", float(value), score)
        if allowed in (None, "Z"):
            for value in cz:
                if round(float(value), 12) in obs_z:
                    continue
                score = (z0 - float(np.sum(self.z_learner.predictive_variance_after(value, qz)))) * weights["Z"]
                n_candidates += 1
                if best is None or score > best[2]:
                    best = ("Z", float(value), score)
        if best is None:
            raise ValueError("没有未观测候选动作")
        return {
            "variable": best[0],
            "value": best[1],
            "score": best[2],
            "weights": weights,
            "n_candidates": n_candidates,
        }

    def save_json(self, path):
        payload = {
            "schema": "causal-rsi-0625-c2b-dual-v1",
            "prior_precision": self.prior_precision,
            "noise_variance": self.noise_variance,
            "x": self.x_learner._x.tolist(),
            "y_x": self.x_learner._y.tolist(),
            "z": self.z_learner._x.tolist(),
            "y_z": self.z_learner._y.tolist(),
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_json(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != "causal-rsi-0625-c2b-dual-v1":
            raise ValueError("未知模型 schema")
        model = cls(
            prior_precision=float(payload["prior_precision"]),
            noise_variance=float(payload["noise_variance"]),
        )
        model.fit(payload["x"], payload["y_x"], payload["z"], payload["y_z"])
        return model


__all__ = ["DualTargetActiveLearner", "FIXED_SEQUENCE", "fixed_sequence"]
