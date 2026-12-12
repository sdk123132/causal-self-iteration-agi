"""C1a：查询条件注意力的神经因果内化模型（纯 NumPy）。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


class CausalInternalizationModel:
    """从合法记录学习干预响应，并在缺少干预证据时输出弃权。"""

    def __init__(self, *, hidden_dim: int = 48, seed: int = 0, intervention_blind: bool = False, prediction_mode: str = "attention"):
        if type(hidden_dim) is not int or hidden_dim <= 0:
            raise ValueError("hidden_dim 必须是正整数")
        if type(seed) is not int:
            raise TypeError("seed 必须是 int")
        if type(intervention_blind) is not bool:
            raise TypeError("intervention_blind 必须是 bool")
        if prediction_mode not in {"attention", "local_linear", "local_cubic"}:
            raise ValueError("未知 prediction_mode")
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.intervention_blind = intervention_blind
        self.prediction_mode = prediction_mode
        rng = np.random.default_rng(seed)
        h = hidden_dim
        scale = np.sqrt(2.0 / (3 + h))
        self.w1 = rng.normal(0.0, scale, size=(3, h))
        self.b1 = np.zeros(h)
        self.wq_q = rng.normal(0.0, 1 / np.sqrt(h), size=h)
        self.wq_h = rng.normal(0.0, 1 / np.sqrt(h), size=h)
        self.bq = np.zeros(h)
        self.wv = rng.normal(0.0, 1 / np.sqrt(h), size=h)
        self.bv = 0.0
        self.w2 = rng.normal(0.0, np.sqrt(2.0 / (2 * h + 1 + h)), size=(2 * h + 1, h))
        self.b2 = np.zeros(h)
        self.w3 = rng.normal(0.0, 1 / np.sqrt(h), size=h)
        self.b3 = 0.0
        self.raw_bandwidth = np.array(0.0)

    def _arrays(self):
        return {
            "w1": self.w1, "b1": self.b1,
            "wq_q": self.wq_q, "wq_h": self.wq_h, "bq": self.bq,
            "wv": self.wv,
            "w2": self.w2, "b2": self.b2,
            "w3": self.w3,
            "raw_bandwidth": self.raw_bandwidth,
        }

    def _digest(self):
        digest = hashlib.sha256()
        for name, array in self._arrays().items():
            value = np.ascontiguousarray(array, dtype=np.float64)
            digest.update(name.encode("ascii"))
            digest.update(str(value.shape).encode("ascii"))
            digest.update(value.tobytes())
        digest.update(np.float64(self.bv).tobytes())
        digest.update(np.float64(self.b3).tobytes())
        return digest.hexdigest()

    @staticmethod
    def _checked_records(records):
        array = np.asarray(records, dtype=np.float64)
        if array.ndim != 3 or array.shape[1:] != (12, 3):
            raise ValueError("records 形状必须是 (batch,12,3)")
        if not np.all(np.isfinite(array)):
            raise ValueError("records 不得含非有限值")
        flags = array[:, :, 2]
        if not np.all((flags == 0.0) | (flags == 1.0)):
            raise ValueError("is_intervention 必须是 0/1")
        return array.copy()

    @staticmethod
    def _checked_queries(queries, batch):
        array = np.asarray(queries, dtype=np.float64)
        if array.shape != (batch,):
            raise ValueError("queries 形状必须与 batch 一致")
        if not np.all(np.isfinite(array)):
            raise ValueError("queries 不得含非有限值")
        return array.copy()

    def _local_prediction(self, x, queries):
        degree = 1 if self.prediction_mode == "local_linear" else 3
        flags = x[:, :, 2]
        has = flags.max(axis=1)
        precision = np.logaddexp(0.0, self.raw_bandwidth)
        scores = -precision * (queries[:, None] - x[:, :, 0]) ** 2
        scores = np.where((has[:, None] > 0.5) & (flags < 0.5), -1e9, scores)
        scores -= scores.max(axis=1, keepdims=True)
        weights = np.exp(scores)
        weights /= weights.sum(axis=1, keepdims=True)
        dx = x[:, :, 0] - queries[:, None]
        columns = [np.ones_like(dx)]
        for power in range(1, degree + 1):
            columns.append(dx**power)
        design = np.stack(columns, axis=2)
        normal = np.einsum("bn,bni,bnj->bij", weights, design, design)
        normal += np.eye(degree + 1)[None, :, :] * 1e-6
        rhs = np.einsum("bn,bni,bn->bi", weights, design, x[:, :, 1])
        coefficients = np.linalg.solve(normal, rhs[:, :, None])[:, :, 0]
        prediction = coefficients[:, 0]
        return prediction

    def _forward(self, records, queries):
        x = records.copy()
        if self.intervention_blind:
            x[:, :, 2] = 0.0
        e = np.tanh(np.einsum("bnf,fh->bnh", x, self.w1) + self.b1)
        has = x[:, :, 2].max(axis=1)
        q = np.tanh(
            queries[:, None] * self.wq_q[None, :]
            + has[:, None] * self.wq_h[None, :]
            + self.bq
        )
        scores = np.einsum("bnh,bh->bn", e, q) / np.sqrt(self.hidden_dim)
        precision = np.logaddexp(0.0, self.raw_bandwidth)
        scores -= precision * (queries[:, None] - x[:, :, 0]) ** 2
        scores = np.where(
            (has[:, None] > 0.5) & (x[:, :, 2] < 0.5),
            -1e9,
            scores,
        )
        scores -= scores.max(axis=1, keepdims=True)
        alpha = np.exp(scores)
        alpha /= alpha.sum(axis=1, keepdims=True)
        values = np.einsum("bnh,h->bn", e, self.wv) + self.bv
        if self.prediction_mode == "attention":
            prediction = np.sum(alpha * values, axis=1)
        else:
            prediction = self._local_prediction(x, queries)
        pooled = np.einsum("bn,bnh->bh", alpha, e)
        a_input = np.concatenate((pooled, q, has[:, None]), axis=1)
        a_hidden = np.tanh(a_input @ self.w2 + self.b2)
        abstain_logit = a_hidden @ self.w3 + self.b3
        return {
            "x": x, "e": e, "has": has, "q": q, "alpha": alpha,
            "values": values, "prediction": prediction, "pooled": pooled,
            "a_input": a_input, "a_hidden": a_hidden,
            "abstain_logit": abstain_logit,
        }

    @staticmethod
    def _sigmoid(value):
        value = np.asarray(value, dtype=np.float64)
        positive = value >= 0
        result = np.empty_like(value)
        result[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
        exp_value = np.exp(value[~positive])
        result[~positive] = exp_value / (1.0 + exp_value)
        return result

    def predict(self, records, queries):
        batch = self._checked_records(records)
        q = self._checked_queries(queries, len(batch))
        cache = self._forward(batch, q)
        return {
            "prediction": cache["prediction"].copy(),
            "abstention_probability": self._sigmoid(cache["abstain_logit"]),
        }

    def counterfactual(self, records, queries, exogenous, exogenous_visible):
        """可见外生根下的同单位反事实；不可见或无机制支持时弃权。"""
        batch = self._checked_records(records)
        q = self._checked_queries(queries, len(batch))
        exogenous = np.asarray(exogenous, dtype=np.float64)
        visible = np.asarray(exogenous_visible, dtype=np.float64)
        if exogenous.shape != (len(batch),) or not np.all(np.isfinite(exogenous)):
            raise ValueError("exogenous 必须是有限 batch 向量")
        if visible.shape != (len(batch),) or not np.all((visible == 0.0) | (visible == 1.0)):
            raise ValueError("exogenous_visible 必须是 0/1 batch 向量")
        if self.prediction_mode == "attention":
            mechanism = self._forward(batch, q)["prediction"]
        else:
            mechanism = self._local_prediction(batch, q)
        has_intervention = batch[:, :, 2].max(axis=1) > 0.5
        can_answer = (visible > 0.5) & has_intervention
        prediction = np.where(can_answer, mechanism + exogenous, 0.0)
        return {
            "prediction": prediction,
            "abstention_probability": np.where(can_answer, 0.0, 1.0),
            "mechanism_prediction": mechanism,
            "can_answer": can_answer,
        }

    def _loss_and_gradients(self, records, queries, targets, abstain):
        batch = self._checked_records(records)
        q = self._checked_queries(queries, len(batch))
        target = np.asarray(targets, dtype=np.float64)
        mask_abstain = np.asarray(abstain, dtype=np.float64)
        if target.shape != (len(batch),) or mask_abstain.shape != (len(batch),):
            raise ValueError("targets/abstain 形状必须与 batch 一致")
        cache = self._forward(batch, q)
        prediction = cache["prediction"]
        logit = cache["abstain_logit"]
        probability = self._sigmoid(logit)
        bce = np.mean(
            np.maximum(logit, 0.0) - logit * mask_abstain
            + np.log1p(np.exp(-np.abs(logit)))
        )
        support = mask_abstain < 0.5
        support_count = max(int(np.sum(support)), 1)
        mse = float(np.sum(((prediction - target) ** 2) * support) / support_count)
        loss = mse + float(bce)

        h = self.hidden_dim
        grads = {name: np.zeros_like(value) for name, value in self._arrays().items()}
        d_logit = (probability - mask_abstain) / len(batch)
        grads["w3"] = cache["a_hidden"].T @ d_logit
        grads["b3"] = np.array(np.sum(d_logit))
        d_a_hidden = d_logit[:, None] * self.w3[None, :]
        d_a_pre = d_a_hidden * (1.0 - cache["a_hidden"] ** 2)
        grads["w2"] = cache["a_input"].T @ d_a_pre
        grads["b2"] = np.sum(d_a_pre, axis=0)
        d_a_input = d_a_pre @ self.w2.T
        d_pooled = d_a_input[:, :h]
        d_q = d_a_input[:, h : 2 * h].copy()

        d_prediction = np.zeros(len(batch), dtype=np.float64)
        if self.prediction_mode == "attention":
            d_prediction[support] = (
                2.0 * (prediction[support] - target[support]) / support_count
            )
        alpha = cache["alpha"]
        values = cache["values"]
        e = cache["e"]
        d_values = d_prediction[:, None] * alpha
        grads["wv"] = np.sum(d_values[:, :, None] * e, axis=(0, 1))
        grads["bv"] = np.array(np.sum(d_values))
        d_e = d_values[:, :, None] * self.wv[None, None, :]
        d_alpha = d_prediction[:, None] * values + np.einsum(
            "bnh,bh->bn", e, d_pooled
        )
        d_e += alpha[:, :, None] * d_pooled[:, None, :]
        d_scores = alpha * (
            d_alpha - np.sum(d_alpha * alpha, axis=1, keepdims=True)
        )
        distance_squared = (queries[:, None] - cache["x"][:, :, 0]) ** 2
        bandwidth_gradient = -1.0 / (1.0 + np.exp(-self.raw_bandwidth))
        grads["raw_bandwidth"] = np.array(
            np.sum(d_scores * bandwidth_gradient * distance_squared)
        )
        d_e += d_scores[:, :, None] * cache["q"][:, None, :] / np.sqrt(h)
        d_q += np.einsum("bn,bnh->bh", d_scores, e) / np.sqrt(h)

        d_pre_e = d_e * (1.0 - e**2)
        grads["w1"] = np.einsum("bnf,bnh->fh", cache["x"], d_pre_e)
        grads["b1"] = np.sum(d_pre_e, axis=(0, 1))
        d_pre_q = d_q * (1.0 - cache["q"] ** 2)
        grads["wq_q"] = np.sum(d_pre_q * q[:, None], axis=0)
        grads["wq_h"] = np.sum(d_pre_q * cache["has"][:, None], axis=0)
        grads["bq"] = np.sum(d_pre_q, axis=0)
        return loss, grads

    def train(self, data, *, epochs, batch_size, learning_rate, seed=0):
        if type(epochs) is not int or epochs <= 0:
            raise ValueError("epochs 必须是正整数")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size 必须是正整数")
        records = self._checked_records(data["records"])
        queries = self._checked_queries(data["queries"], len(records))
        targets = np.asarray(data["targets"], dtype=np.float64)
        abstain = np.asarray(data["abstain"], dtype=np.float64)
        rng = np.random.default_rng(seed)
        params = self._arrays()
        first = {name: np.zeros_like(value) for name, value in params.items()}
        second = {name: np.zeros_like(value) for name, value in params.items()}
        state = {"bv": (0.0, 0.0), "b3": (0.0, 0.0)}
        step = 0
        history = []
        beta1, beta2 = 0.9, 0.999
        for _ in range(epochs):
            order = rng.permutation(len(records))
            epoch_losses = []
            for start in range(0, len(records), batch_size):
                index = order[start : start + batch_size]
                loss, grads = self._loss_and_gradients(
                    records[index], queries[index], targets[index], abstain[index]
                )
                step += 1
                for name, parameter in params.items():
                    gradient = grads[name]
                    first[name] = beta1 * first[name] + (1 - beta1) * gradient
                    second[name] = beta2 * second[name] + (1 - beta2) * gradient**2
                    m_hat = first[name] / (1 - beta1**step)
                    v_hat = second[name] / (1 - beta2**step)
                    parameter -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
                for name in ("bv", "b3"):
                    gradient = float(grads[name])
                    m, v = state[name]
                    m = beta1 * m + (1 - beta1) * gradient
                    v = beta2 * v + (1 - beta2) * gradient**2
                    state[name] = (m, v)
                    value = float(getattr(self, name))
                    value -= learning_rate * (m / (1 - beta1**step)) / (
                        np.sqrt(v / (1 - beta2**step)) + 1e-8
                    )
                    setattr(self, name, value)
                epoch_losses.append(loss)
            history.append(float(np.mean(epoch_losses)))
        return history

    def save_json(self, path):
        path = Path(path)
        payload = {
            "schema": "causal-rsi-0614-causal-internalization-v1",
            "hidden_dim": self.hidden_dim,
            "seed": self.seed,
            "intervention_blind": self.intervention_blind,
            "prediction_mode": self.prediction_mode,
            "parameters": {name: value.tolist() for name, value in self._arrays().items()},
            "bv": float(self.bv),
            "b3": float(self.b3),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_json(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != "causal-rsi-0614-causal-internalization-v1":
            raise ValueError("未知模型 schema")
        model = cls(
            hidden_dim=int(payload["hidden_dim"]),
            seed=int(payload["seed"]),
            intervention_blind=bool(payload["intervention_blind"]),
            prediction_mode=str(payload["prediction_mode"]),
        )
        for name, value in payload["parameters"].items():
            setattr(model, name, np.asarray(value, dtype=np.float64))
        model.bv = float(payload["bv"])
        model.b3 = float(payload["b3"])
        return model


__all__ = ["CausalInternalizationModel"]
