"""M8-1：共享循环状态的模型内生神经驱动。

环境只返回下一观测；目标、价值和内在奖励均由本模型内部产生。
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable

import numpy as np


class EndogenousDriveModel:
    """世界模型、内生目标、学习进度价值和行动策略共享一个可训练状态。"""

    def __init__(
        self,
        obs_dim: int,
        action_count: int,
        *,
        hidden_dim: int = 24,
        goal_dim: int = 8,
        seed: int = 0,
        learning_rate: float = 0.02,
        ema_momentum: float = 0.2,
        epsilon: float = 0.15,
        gradient_clip: float = 5.0,
        policy_mode: str = "intrinsic",
        enabled: bool = False,
    ) -> None:
        for name, value in (
            ("obs_dim", obs_dim),
            ("action_count", action_count),
            ("hidden_dim", hidden_dim),
            ("goal_dim", goal_dim),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if type(seed) is not int:
            raise TypeError("seed 必须是 int")
        for name, value in (
            ("learning_rate", learning_rate),
            ("ema_momentum", ema_momentum),
            ("gradient_clip", gradient_clip),
        ):
            if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是有限正数")
        if not 0.0 < float(ema_momentum) <= 1.0:
            raise ValueError("ema_momentum 必须在 (0,1] 内")
        if type(epsilon) not in (float, int) or not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon 必须在 [0,1] 内")
        if type(enabled) is not bool:
            raise TypeError("enabled 必须是 bool")
        if policy_mode not in {"intrinsic", "random", "fixed"}:
            raise ValueError("未知 policy_mode")

        self.obs_dim = obs_dim
        self.action_count = action_count
        self.hidden_dim = hidden_dim
        self.goal_dim = goal_dim
        self.seed = seed
        self.learning_rate = float(learning_rate)
        self.ema_momentum = float(ema_momentum)
        self.epsilon = float(epsilon)
        self.gradient_clip = float(gradient_clip)
        self.policy_mode = policy_mode
        self.enabled = enabled
        self._rng = np.random.default_rng(seed)

        def matrix(rows, columns, scale=1.0):
            values = self._rng.normal(0.0, 1.0, size=(rows, columns))
            return values * (scale * np.sqrt(2.0 / (rows + columns)))

        self._w_x = matrix(obs_dim, hidden_dim)
        self._w_h = matrix(hidden_dim, hidden_dim)
        self._b_h = np.zeros(hidden_dim, dtype=np.float64)
        self._w_g = matrix(hidden_dim, goal_dim)
        self._b_g = np.zeros(goal_dim, dtype=np.float64)
        self._w_w = matrix(hidden_dim + goal_dim + action_count, obs_dim, 0.2)
        self._b_w = np.zeros(obs_dim, dtype=np.float64)
        self._w_v = matrix(hidden_dim + goal_dim + action_count, action_count, 0.05)
        self._b_v = np.zeros(action_count, dtype=np.float64)
        self._w_p = matrix(hidden_dim + goal_dim, action_count, 0.2)
        self._b_p = np.zeros(action_count, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        """清空运行状态，不重置已学习参数。"""
        self._hidden = np.zeros(self.hidden_dim, dtype=np.float64)
        self._error_ema = None
        self._pending = None
        self._fixed_action = 0

    def _observation(self, value) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (self.obs_dim,):
            raise ValueError(f"观测形状必须是 {(self.obs_dim,)}")
        if not np.all(np.isfinite(array)):
            raise ValueError("观测不得含 NaN/Infinity")
        return array.copy()

    def decide(self, observation, *, explore: bool = True) -> dict[str, object] | None:
        """完全由当前模型状态生成目标和动作；没有目标或奖励参数。"""
        if not self.enabled:
            return None
        if self._pending is not None:
            raise RuntimeError("上一动作尚未 learn")
        if type(explore) is not bool:
            raise TypeError("explore 必须是 bool")
        x = self._observation(observation)
        previous_hidden = self._hidden.copy()
        hidden = np.tanh(x @ self._w_x + previous_hidden @ self._w_h + self._b_h)
        goal = np.tanh(hidden @ self._w_g + self._b_g)
        shared = np.concatenate((hidden, goal))
        base_logits = shared @ self._w_p + self._b_p

        candidate_states = np.zeros(
            (self.action_count, self.hidden_dim + self.goal_dim + self.action_count),
            dtype=np.float64,
        )
        candidate_states[:, : self.hidden_dim + self.goal_dim] = shared
        candidate_states[:, self.hidden_dim + self.goal_dim :] = np.eye(self.action_count)
        values = np.sum(candidate_states * self._w_v.T, axis=1) + self._b_v
        logits = base_logits + values
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= np.sum(probabilities)
        if explore and self.policy_mode == "random":
            action = int(self._rng.integers(self.action_count))
        elif explore and self.policy_mode == "fixed":
            action = self._fixed_action
            self._fixed_action = (self._fixed_action + 1) % self.action_count
        elif explore and self._rng.random() < self.epsilon:
            action = int(self._rng.integers(self.action_count))
        elif explore:
            action = int(self._rng.choice(self.action_count, p=probabilities))
        else:
            action = int(np.argmax(logits))

        if not explore:
            behavior_probability = float(probabilities[action])
        elif self.policy_mode == "random":
            behavior_probability = 1.0 / self.action_count
        elif self.policy_mode == "fixed":
            behavior_probability = 1.0
        else:
            behavior_probability = float(
                (1.0 - self.epsilon) * probabilities[action]
                + self.epsilon / self.action_count
            )
        importance = float(probabilities[action] / behavior_probability)

        state = candidate_states[action].copy()
        prediction = state @ self._w_w + self._b_w
        self._hidden = hidden.copy()
        self._pending = {
            "x": x,
            "previous_hidden": previous_hidden,
            "hidden": hidden,
            "goal": goal,
            "shared": shared,
            "candidate_states": candidate_states,
            "values": values,
            "probabilities": probabilities,
            "behavior_probability": behavior_probability,
            "importance": importance,
            "action": action,
            "state": state,
            "prediction": prediction,
        }
        return {
            "action": action,
            "goal": goal.copy(),
            "hidden": hidden.copy(),
            "base_logits": base_logits.copy(),
            "values": values.copy(),
            "logits": logits.copy(),
            "probabilities": probabilities.copy(),
            "prediction": prediction.copy(),
        }

    def world_prediction(self, observation, action: int) -> np.ndarray:
        """从零隐状态做无副作用的冻结世界预测，供外部独立评价。"""
        if not self.enabled:
            raise RuntimeError("disabled 模型不执行世界预测")
        if type(action) is not int or not 0 <= action < self.action_count:
            raise ValueError("action 超出合法动作空间")
        x = self._observation(observation)
        hidden = np.tanh(x @ self._w_x + self._b_h)
        goal = np.tanh(hidden @ self._w_g + self._b_g)
        state = np.concatenate((hidden, goal, np.eye(self.action_count)[action]))
        return state @ self._w_w + self._b_w

    @staticmethod
    def _digest(arrays) -> str:
        digest = hashlib.sha256()
        for array in arrays:
            contiguous = np.ascontiguousarray(array, dtype=np.float64)
            digest.update(str(contiguous.shape).encode("ascii"))
            digest.update(contiguous.tobytes())
        return digest.hexdigest()

    def parameter_digests(self) -> dict[str, str]:
        """按责任层给出学习前后参数摘要，不暴露任何环境真值。"""
        return {
            "encoder": self._digest((self._w_x, self._w_h, self._b_h)),
            "goal": self._digest((self._w_g, self._b_g)),
            "world": self._digest((self._w_w, self._b_w)),
            "value": self._digest((self._w_v, self._b_v)),
            "policy": self._digest((self._w_p, self._b_p)),
        }

    def learn(self, next_observation) -> dict[str, object]:
        """仅用自身预测误差历史构造内在奖励并联合更新模型。"""
        if self._pending is None:
            raise RuntimeError("learn 前必须 decide")
        target = self._observation(next_observation)
        cache = self._pending
        prediction = cache["prediction"]
        residual = prediction - target
        pre_error = float(np.mean(residual**2))
        if self._error_ema is None:
            intrinsic = 0.0
            previous_ema = pre_error
        else:
            previous_ema = self._error_ema
            intrinsic = float(previous_ema - pre_error)

        x = cache["x"]
        previous_hidden = cache["previous_hidden"]
        hidden = cache["hidden"]
        goal = cache["goal"]
        shared = cache["shared"]
        candidate_states = cache["candidate_states"]
        values = cache["values"]
        probabilities = cache["probabilities"]
        behavior_probability = cache["behavior_probability"]
        importance = cache["importance"]
        action = cache["action"]
        state = cache["state"]

        # 世界模型 MSE；导数同时回到目标和循环观测编码。
        d_prediction = 2.0 * residual / self.obs_dim
        gradients = {
            "w_w": np.outer(state, d_prediction),
            "b_w": d_prediction.copy(),
        }
        d_state_world = self._w_w @ d_prediction
        d_shared = d_state_world[: self.hidden_dim + self.goal_dim].copy()

        if intrinsic != 0.0:
            # 价值预测自身实现的学习进度，策略以同一内部信号强化所选动作。
            d_values = np.zeros(self.action_count, dtype=np.float64)
            d_values[action] = importance * (values[action] - intrinsic)
            d_logits = importance * intrinsic * probabilities.copy()
            d_logits[action] -= importance * intrinsic
            d_values += d_logits
            gradients["w_p"] = np.outer(shared, d_logits)
            gradients["b_p"] = d_logits.copy()
            gradients["w_v"] = candidate_states.T * d_values
            gradients["b_v"] = d_values.copy()
            d_shared += self._w_p @ d_logits
            d_candidate_states = d_values[:, None] * self._w_v.T
            d_shared += np.sum(
                d_candidate_states[:, : self.hidden_dim + self.goal_dim], axis=0
            )
        else:
            # 零内在奖励消融：价值和策略完全冻结，只允许世界模型学习。
            gradients["w_p"] = np.zeros_like(self._w_p)
            gradients["b_p"] = np.zeros_like(self._b_p)
            gradients["w_v"] = np.zeros_like(self._w_v)
            gradients["b_v"] = np.zeros_like(self._b_v)

        d_hidden = d_shared[: self.hidden_dim].copy()
        d_goal = d_shared[self.hidden_dim :]
        d_goal_preactivation = d_goal * (1.0 - goal**2)
        gradients["w_g"] = np.outer(hidden, d_goal_preactivation)
        gradients["b_g"] = d_goal_preactivation.copy()
        d_hidden += d_goal_preactivation @ self._w_g.T

        d_hidden_preactivation = d_hidden * (1.0 - hidden**2)
        gradients["w_x"] = np.outer(x, d_hidden_preactivation)
        gradients["w_h"] = np.outer(previous_hidden, d_hidden_preactivation)
        gradients["b_h"] = d_hidden_preactivation.copy()

        names = (
            "w_x", "w_h", "b_h", "w_g", "b_g", "w_w", "b_w", "w_v", "b_v", "w_p", "b_p"
        )
        norm = float(np.sqrt(sum(np.sum(gradients[name] ** 2) for name in names)))
        scale = min(1.0, self.gradient_clip / max(norm, 1e-12))
        for name in names:
            parameter = getattr(self, "_" + name)
            if parameter.shape != gradients[name].shape:
                raise ValueError(
                    f"梯度形状失配 {name}: {parameter.shape} != {gradients[name].shape}"
                )
            parameter -= self.learning_rate * scale * gradients[name]
            if not np.all(np.isfinite(parameter)):
                raise FloatingPointError(f"参数 {name} 出现非有限值")

        head_post_residual = state @ self._w_w + self._b_w - target
        head_post_error = float(np.mean(head_post_residual**2))
        post_hidden = np.tanh(x @ self._w_x + previous_hidden @ self._w_h + self._b_h)
        post_goal = np.tanh(post_hidden @ self._w_g + self._b_g)
        post_state = np.concatenate(
            (post_hidden, post_goal, np.eye(self.action_count)[action])
        )
        post_residual = post_state @ self._w_w + self._b_w - target
        post_error = float(np.mean(post_residual**2))
        self._error_ema = (
            (1.0 - self.ema_momentum) * previous_ema + self.ema_momentum * pre_error
        )
        self._pending = None
        return {
            "action": action,
            "goal": goal.tolist(),
            "pre_error": pre_error,
            "head_post_error": head_post_error,
            "post_error": post_error,
            "intrinsic_reward": intrinsic,
            "error_ema": float(self._error_ema),
            "policy_probability": float(probabilities[action]),
            "behavior_probability": behavior_probability,
            "importance_weight": importance,
            "gradient_norm": norm,
        }


def run_episode(
    model: EndogenousDriveModel,
    initial_observation,
    environment: Callable[[int], object],
    *,
    max_steps: int,
) -> dict[str, object]:
    """只连接模型与环境；不生成目标、不计算奖励、不选择动作。"""
    if type(model) is not EndogenousDriveModel:
        raise TypeError("model 必须是 EndogenousDriveModel")
    if not callable(environment):
        raise TypeError("environment 必须可调用")
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps 必须是非负 int")
    if not model.enabled:
        return {"status": "disabled", "environment_calls": 0, "records": []}

    observation = model._observation(initial_observation)
    records = []
    for _ in range(max_steps):
        decision = model.decide(observation)
        observation = model._observation(environment(decision["action"]))
        records.append(model.learn(observation))
    return {
        "status": "completed",
        "environment_calls": len(records),
        "records": records,
        "final_parameters": model.parameter_digests(),
    }
