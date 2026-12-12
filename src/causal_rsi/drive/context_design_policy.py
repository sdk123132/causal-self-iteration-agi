"""D-0 性质 3：任务内自适应序贯设计 + 上下文条件化设计策略。

0678 结果：全局任务内 D-optimal 自适应在本装置无益，但小支撑半径 R 时有利。
0680 结果：按 R 阈值选择设计的策略在留出上下文上 PASS_SCOPED。
本模块把探针逻辑固化为可复用、可测试的实现（无端到端训练）。
"""
from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

DEFAULT_TARGETS = np.array([-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9])


def _phi(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.column_stack((np.ones_like(z), z, z ** 2, z ** 3))


class SequentialDOptimalDesigner:
    """归一化 z∈[-1,1] 上的三次基 D-optimal 贪心设计（2 端点 + n_extra 步）。

    目标：使 targets 上的预测方差和最大。确定性、无随机。
    """

    def __init__(self, lambda_: float = 1e-4, n_extra: int = 6,
                 targets: np.ndarray | None = None, n_candidates: int = 201) -> None:
        self.lambda_ = float(lambda_)
        self.n_extra = int(n_extra)
        self.targets = DEFAULT_TARGETS if targets is None else np.asarray(targets, dtype=np.float64)
        self.n_candidates = int(n_candidates)

    def design(self) -> np.ndarray:
        candidates = np.linspace(-1.0, 1.0, self.n_candidates)
        chosen = np.array([-1.0, 1.0])
        for _ in range(self.n_extra):
            design = _phi(chosen)
            precision = self.lambda_ * np.eye(4) + design.T @ design
            inv = np.linalg.pinv(precision)
            cand = _phi(candidates)
            scores = np.einsum("ij,ij->i", cand @ inv, cand)
            for z in chosen:
                scores[np.isclose(candidates, z, atol=1e-9)] = -np.inf
            chosen = np.append(chosen, candidates[int(np.argmax(scores))])
        return np.sort(chosen)

    def fit_predict(self, z_points: np.ndarray, y_points: np.ndarray) -> np.ndarray:
        design = _phi(np.asarray(z_points, dtype=np.float64))
        precision = self.lambda_ * np.eye(4) + design.T @ design
        beta = np.linalg.solve(precision, design.T @ np.asarray(y_points, dtype=np.float64))
        return _phi(self.targets) @ beta


class ContextDesignPolicy:
    """冻结规则类 pi_r0：R<=r0 用 'new'(自适应)，否则用 'old'(均匀)。

    fit 只使用训练任务的平均 MSE 学 r0；choose 对给定 R 返回臂名。
    """

    def __init__(self, r0_min: float = 0.3, r0_max: float = 2.6, step: float = 0.05) -> None:
        self._grid = np.arange(r0_min, r0_max + 1e-12, step)
        self.r0: float | None = None

    def fit(self, tasks: Iterable[Mapping[str, float]]) -> "ContextDesignPolicy":
        rows = list(tasks)
        if not rows:
            raise ValueError("tasks 不能为空")
        best_r0, best_val = None, None
        for r0 in self._grid:
            val = np.mean([t["new"] if t["R"] <= r0 else t["old"] for t in rows])
            if best_val is None or val < best_val - 1e-12:
                best_r0, best_val = float(r0), float(val)
        self.r0 = best_r0
        return self

    def choose(self, R: float) -> str:
        if self.r0 is None:
            raise RuntimeError("先 fit")
        return "new" if float(R) <= self.r0 else "old"


__all__ = ["SequentialDOptimalDesigner", "ContextDesignPolicy", "DEFAULT_TARGETS"]
