"""0870 本地小模型提议器核心（默认关闭，不改 propose()/self_modify_once 默认路径）。

预注册 docs/0870；更正冻结 docs/0877（F-1~F-6）。纲领坐标 Q3/Q7，L4 前置。
只从「自身候选过四关的经历」学习的提议分布：本模块提供纯计算原语——
骨架枚举、规范 body、Fraction 精确最小二乘、特征（raw / interp）、
小型 MLP（初始化 / 前向 / 交叉熵与解析梯度 / Adam）、带种子采样与存档行。

原则（0870 §1）：随机性与学习只发生在提议器里；四关、信任根、采用策略、
留出评分对小模型完全封闭；每次采样都被记录，且可在不训练不采样下重放后果。

约束：仅依赖 NumPy 与标准库；无 I/O、无网络、不读图、不读 SCORE、不读族标签。
进程启动时须由调用方设置 OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1。
"""
from __future__ import annotations

import hashlib
import itertools
from fractions import Fraction

import numpy as np

RPOINTS = (-3, -2, -1, 0, 1, 2)
NS_NN = "0870-NN"
NS_PRIOR = "0870-PRIOR"
NS_INTERP = "0870-INTERP"
INIT_SEED = 870003
SHUFFLE_SEED = 870004
MAX_SKELETONS = 23
SAMPLE_LIMIT = 200
SAMPLE_K = 3

# Adam 冻结超参（0870 §4.2）
ADAM_LR = 2e-3
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8
_PARAM_ORDER = ("W1", "W2", "U", "A", "b1", "b2", "c")


def _lit(v):
    return {"type": "lit", "value": v}


def _var(n):
    return {"type": "var", "name": n}


def _op(n, *args):
    return {"type": "op", "op": n, "args": list(args)}


def build_body(skeleton: tuple[int, ...], coeffs: tuple[int, ...]) -> dict:
    """规范 body（0870 §4.5）：幂降序；p=0 lit(c)；p≥1 mul(lit(c), 左结合 p 个 r)；
    项间左结合 add。调用方保证 skeleton 与 coeffs 等长。"""
    terms = []
    for pw, c in zip(skeleton, coeffs):
        if pw == 0:
            terms.append(_lit(int(c)))
        else:
            rpow = _var("r")
            for _ in range(pw - 1):
                rpow = _op("mul", rpow, _var("r"))
            terms.append(_op("mul", _lit(int(c)), rpow))
    body = terms[0]
    for term in terms[1:]:
        body = _op("add", body, term)
    return body


def _body_metrics(skeleton: tuple[int, ...]) -> tuple[int, int]:
    """不依赖 validate 的轻量计数（仅用于枚举），与受信任函数在同族 body 上等价；
    契约 test_skeleton_count_matches_trusted_functions 逐项核对。"""
    from ..ir.expr import If, Op, expr_from_dict  # 局部 import，避免模块级副作用
    e = expr_from_dict(build_body(skeleton, (1,) * len(skeleton)))

    def ast(x):
        if type(x) is Op:
            return 1 + sum(ast(a) for a in x.args)
        if type(x) is If:
            return 1 + ast(x.cond) + ast(x.then) + ast(x.otherwise)
        return 1

    def ops(x):
        if type(x) is Op:
            return 1 + sum(ops(a) for a in x.args)
        if type(x) is If:
            return ops(x.cond) + ops(x.then) + ops(x.otherwise)
        return 0

    return ast(e), ops(e)


_enum_cache: tuple[tuple[int, ...], ...] | None = None


def enumerate_skeletons() -> tuple[tuple[int, ...], ...]:
    """骨架集合 SK：项数 1–3，p∈{0,1,2,3,4}，降序互异；body _ast_size≤19 且 _op_count≤9。
    预期 23 个（契约断言）；(4,3,1)=21/10 与 (4,3,2)=23/11 被剔除。"""
    global _enum_cache
    if _enum_cache is not None:
        return _enum_cache
    out = []
    for k in (1, 2, 3):
        for combo in itertools.combinations((4, 3, 2, 1, 0), k):
            a, o = _body_metrics(combo)
            if a <= 19 and o <= 9:
                out.append(combo)
    result = tuple(sorted(out, reverse=True))
    _enum_cache = result
    return result


def fit_coefficients(skeleton: tuple[int, ...], points: list[tuple[int, int]]) -> tuple[int, ...] | None:
    """对 6 个证据方程做精确最小二乘（Fraction 法方程消元）。
    设计矩阵 A[i][j]=r_i^skeleton_j；满列秩则解 c_j 取 int(round(c_j))；奇异返回 None。"""
    n = len(skeleton)
    if len(points) < n:
        return None
    A = [[Fraction(r ** p) for p in skeleton] for r, m in points]
    b = [Fraction(m) for r, m in points]
    ATA = [[sum(A[i][a] * A[i][c] for i in range(len(points))) for c in range(n)] for a in range(n)]
    ATb = [sum(A[i][a] * b[i] for i in range(len(points))) for a in range(n)]
    M = [row[:] + [ATb[i]] for i, row in enumerate(ATA)]
    for col in range(n):
        piv = next((i for i in range(col, n) if M[i][col] != 0), None)
        if piv is None:
            return None
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for i in range(n):
            if i != col and M[i][col] != 0:
                f = M[i][col]
                M[i] = [M[i][j] - f * M[col][j] for j in range(n + 1)]
    return tuple(int(round(M[i][n])) for i in range(n))


def fit_candidate_body(skeleton: tuple[int, ...], points: list[tuple[int, int]]) -> dict:
    """拟合骨架得规范候选 body；奇异直接抛 ValueError（由闭环记为 propose_failed）。"""
    cs = fit_coefficients(skeleton, points)
    if cs is None:
        raise ValueError("singular design matrix in coefficient fit")
    return build_body(skeleton, cs)


def vandermonde_coeffs(points: list[tuple[int, int]]) -> tuple[Fraction, ...]:
    """NN-INTERP 特征（0870 §4.4）：对 6 点解 6×6 Vandermonde（Fraction 精确消元），
    返回 c_0..c_5（V[i][j]=r_i^j）。点数不足或非 6 点抛 ValueError。"""
    if len(points) != 6:
        raise ValueError("vandermonde requires exactly 6 points")
    n = 6
    V = [[Fraction(r ** j) for j in range(n)] for r, m in points]
    b = [Fraction(m) for r, m in points]
    M = [V[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = next((i for i in range(col, n) if M[i][col] != 0), None)
        if piv is None:
            raise ValueError("singular vandermonde")
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for i in range(n):
            if i != col and M[i][col] != 0:
                f = M[i][col]
                M[i] = [M[i][j] - f * M[col][j] for j in range(n + 1)]
    return tuple(M[i][n] for i in range(n))


def features_raw(points: list[tuple[int, int]]) -> np.ndarray:
    """0870 §4.1 / F-1：x_i = float(m_i)/float(max|m_i|)，float64；max=0 抛错。"""
    ms = np.array([float(m) for r, m in points], dtype=np.float64)
    mx = float(np.max(np.abs(ms)))
    if mx == 0.0:
        raise ValueError("max|m| == 0")
    return ms / mx


def features_interp(points: list[tuple[int, int]]) -> np.ndarray:
    """0870 §4.4：φ_j = |c_j| / Σ_k |c_k|；c 来自 Vandermonde 精确解。"""
    cs = vandermonde_coeffs(points)
    total = sum(abs(c) for c in cs)
    if total == 0:
        raise ValueError("zero vandermonde coefficients")
    return np.array([float(abs(c) / total) for c in cs], dtype=np.float64)


def task_seed(ns: str, task_id: str) -> int:
    """0870 §4.3：sha256(ns + ':' + task_id) 前 8 字节大端 int。"""
    return int.from_bytes(hashlib.sha256((ns + ":" + task_id).encode("utf-8")).digest()[:8], "big")


def sample_skeleton_indices(probs: np.ndarray, ns: str, task_id: str) -> list[int]:
    """0870 §4.3：重复 Generator(PCG64(seed)).choice(23,p=probs) 取 3 个互异骨架，
    满 200 次不足则按概率降序（并列取小下标，稳定排序）补齐。"""
    p = np.asarray(probs, dtype=np.float64)
    if p.shape != (MAX_SKELETONS,):
        raise ValueError(f"probs must have shape ({MAX_SKELETONS},)")
    rng = np.random.Generator(np.random.PCG64(task_seed(ns, task_id)))
    picked: list[int] = []
    seen: set[int] = set()
    for _ in range(SAMPLE_LIMIT):
        i = int(rng.choice(MAX_SKELETONS, p=p))
        if i not in seen:
            seen.add(i)
            picked.append(i)
        if len(picked) == SAMPLE_K:
            return picked
    for i in np.argsort(-p, kind="stable").tolist():
        i = int(i)
        if i not in seen:
            seen.add(i)
            picked.append(i)
        if len(picked) == SAMPLE_K:
            break
    if len(picked) < SAMPLE_K:
        raise ValueError("cannot fill distinct skeletons")
    return picked


def _points_from_evidence(evidence, mode: str) -> list[tuple[int, int]]:
    """F-1（0877）：从 evidence 全部条目取 expected 含键 m 者；r=observations['r']，
    m=expected['m']；r 升序恰 [-3,-2,-1,0,1,2]、无重复、条目数恰 6；r/m 按 int。"""
    pairs = []
    for ev in evidence:
        exp = ev.expected
        if "m" not in exp:
            continue
        obs = ev.observations
        if "r" not in obs:
            raise ValueError("evidence item with m lacks observations.r")
        r = obs["r"]
        m = exp["m"]
        if type(r) is not int or type(m) is not int:
            raise ValueError("r and m must be int")
        pairs.append((r, m))
    pairs.sort(key=lambda t: t[0])
    rs = [r for r, _ in pairs]
    if len(pairs) != 6 or rs != list(RPOINTS) or len(set(rs)) != 6:
        raise ValueError("evidence r must be exactly [-3,-2,-1,0,1,2]")
    return pairs


def features_from_evidence(evidence, mode: str) -> np.ndarray:
    """从 Evidence 序列提取特征；mode ∈ {'raw','interp'}。"""
    if mode not in ("raw", "interp"):
        raise ValueError("mode must be raw or interp")
    points = _points_from_evidence(evidence, mode)
    return features_raw(points) if mode == "raw" else features_interp(points)


class Model:
    """0870 §4.2 小型 MLP：logits = A x + U·tanh(W2·tanh(W1 x + b1) + b2) + c。
    W1∈R^{6×H}, W2∈R^{H×H}, U∈R^{H×23}, A∈R^{6×23}；偏置与 c 初始 0。"""

    def __init__(self, hidden: int, n_out: int = MAX_SKELETONS, seed: int = INIT_SEED):
        if hidden <= 0 or n_out <= 0:
            raise ValueError("hidden/n_out must be positive")
        self.hidden = int(hidden)
        self.n_out = int(n_out)
        rng = np.random.Generator(np.random.PCG64(seed))
        self.W1 = rng.normal(0, 1 / np.sqrt(6), size=(6, self.hidden))
        self.W2 = rng.normal(0, 1 / np.sqrt(self.hidden), size=(self.hidden, self.hidden))
        self.U = rng.normal(0, 1 / np.sqrt(self.hidden), size=(self.hidden, self.n_out))
        self.A = rng.normal(0, 1 / np.sqrt(6), size=(6, self.n_out))
        self.b1 = np.zeros(self.hidden, dtype=np.float64)
        self.b2 = np.zeros(self.hidden, dtype=np.float64)
        self.c = np.zeros(self.n_out, dtype=np.float64)

    def params(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in _PARAM_ORDER}

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        h1 = np.tanh(self.W1.T @ x + self.b1)
        h2 = np.tanh(self.W2.T @ h1 + self.b2)
        return self.A.T @ x + self.U.T @ h2 + self.c

    def loss_and_grad(self, batch: list[tuple[np.ndarray, list[int]]]) -> tuple[float, dict[str, np.ndarray]]:
        """批内平均交叉熵；正例为每样本过关骨架下标集合，多正例取对数概率均值。
        返回 (平均 loss, 各参数平均梯度)。梯度经数值梯度核对（<1e-6）。"""
        N = len(batch)
        if N == 0:
            raise ValueError("empty batch")
        grads = {k: np.zeros_like(v) for k, v in self.params().items()}
        total = 0.0
        for x, pos in batch:
            x = np.asarray(x, dtype=np.float64)
            if not pos:
                raise ValueError("empty positive set")
            h1 = np.tanh(self.W1.T @ x + self.b1)
            h2 = np.tanh(self.W2.T @ h1 + self.b2)
            logits = self.A.T @ x + self.U.T @ h2 + self.c
            mx = float(np.max(logits))
            ex = np.exp(logits - mx)
            denom = float(ex.sum())
            logp = logits - mx - np.log(denom)
            total += -float(np.mean([logp[j] for j in pos]))

            dlogits = np.zeros(self.n_out, dtype=np.float64)
            for j in pos:
                dlogits[j] -= 1.0 / (len(pos) * N)
            p = ex / denom
            dlogits -= p * float(np.sum(dlogits))

            gc = dlogits.copy()
            gA = np.outer(x, dlogits)
            gU = np.outer(h2, dlogits)
            dh2 = (self.U @ dlogits) * (1 - h2 ** 2)
            gb2 = dh2.copy()
            gW2 = np.outer(h1, dh2)
            dh1 = (self.W2 @ dh2) * (1 - h1 ** 2)
            gb1 = dh1.copy()
            gW1 = np.outer(x, dh1)
            for k, g in (("W1", gW1), ("W2", gW2), ("U", gU), ("A", gA),
                         ("b1", gb1), ("b2", gb2), ("c", gc)):
                grads[k] += g
        return total / N, grads


class AdamState:
    """Adam 一阶/二阶矩，形状与 Model 参数一致，初始全零。"""

    def __init__(self, model: Model):
        self.m = {k: np.zeros_like(v) for k, v in model.params().items()}
        self.v = {k: np.zeros_like(v) for k, v in model.params().items()}


def adam_step(model: Model, grads: dict[str, np.ndarray], state: AdamState, t: int) -> None:
    """带偏置校正的 Adam 步（lr 2e-3, β=(0.9,0.999), eps 1e-8）；原地更新 model 与 state。"""
    if t < 1:
        raise ValueError("t must be >= 1")
    bc1 = 1.0 - ADAM_BETA1 ** t
    bc2 = 1.0 - ADAM_BETA2 ** t
    for k in _PARAM_ORDER:
        g = grads[k]
        state.m[k] = ADAM_BETA1 * state.m[k] + (1 - ADAM_BETA1) * g
        state.v[k] = ADAM_BETA2 * state.v[k] + (1 - ADAM_BETA2) * (g * g)
        mhat = state.m[k] / bc1
        vhat = state.v[k] / bc2
        setattr(model, k, getattr(model, k) - ADAM_LR * mhat / (np.sqrt(vhat) + ADAM_EPS))


def model_digest(model: Model) -> str:
    """权重逐字节规范的 sha256（float64 little-endian 原始字节，键按固定顺序）。"""
    h = hashlib.sha256()
    for k in _PARAM_ORDER:
        h.update(k.encode("ascii"))
        h.update(np.ascontiguousarray(getattr(model, k), dtype=np.float64).tobytes())
    return h.hexdigest()


__all__ = [
    "RPOINTS", "NS_NN", "NS_PRIOR", "NS_INTERP", "INIT_SEED", "SHUFFLE_SEED",
    "MAX_SKELETONS", "SAMPLE_LIMIT", "SAMPLE_K", "ADAM_LR", "ADAM_BETA1",
    "ADAM_BETA2", "ADAM_EPS", "build_body", "enumerate_skeletons",
    "fit_coefficients", "fit_candidate_body", "vandermonde_coeffs",
    "features_raw", "features_interp", "task_seed", "sample_skeleton_indices",
    "features_from_evidence", "Model", "AdamState", "adam_step", "model_digest",
]
