"""0870 契约：本地小模型提议器（只从四关过关经历学习，同起点等预算对照）。

预注册 docs/0870；更正冻结 docs/0877（F-1~F-6）。纲领坐标 Q3/Q7，L4 前置。
本测试是纯离线装置契约，不训练、不跑正式双跑、不改任何封存件与默认路径。

覆盖：
- 骨架枚举 SK=23，与 validate 受信任计数函数一致（(4,3,0)=19/9 在界内，
  (4,3,1)/(4,3,2) 超界被剔除）；
- F-1 特征输入写死（从 evidence 实参取 6 个 (r,m)，r 升序恰 [-3..2]）；
- Vandermonde 精确插值、raw 特征归一化；
- MLP 初始化确定性、前向、七组解析梯度 vs 数值梯度（<1e-6）；
- Adam 步确定性与非平凡更新；
- 带种子采样互异 3 个、确定性、补齐路径；
- 默认路径守卫（import nn_propose 不改变 loop._propose_fn）。

本契约先于实现写入，缺模块时为红；实现后转绿（0870 §11 第 2 步 / §13.3）。
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_rsi.ir.expr import expr_from_dict  # noqa: E402
from causal_rsi.modify import loop as loop_mod  # noqa: E402
from causal_rsi.modify.evidence import Evidence  # noqa: E402
from causal_rsi.modify.propose import propose  # noqa: E402
from causal_rsi.modify.validate import _ast_size, _op_count  # noqa: E402

from causal_rsi.modify import nn_propose as nn  # noqa: E402


RPOINTS = (-3, -2, -1, 0, 1, 2)


def _mk_evidence(spec, m_values):
    """按 F-1 构造 6 条 Evidence：expected 含 m，observations 含 r。"""
    out = []
    for i, r in enumerate(RPOINTS):
        role = "history" if r == 0 else "counterexample"
        out.append(Evidence(
            f"e{i}", role, {"r": r},
            {"r": r, "m": m_values[i], "y": m_values[i] + 3},
        ))
    return tuple(out)


def test_skeleton_enumeration_is_23():
    sk = nn.enumerate_skeletons()
    assert len(sk) == 23
    assert sk == tuple(sorted(sk, reverse=True))
    assert (4, 3, 0) in sk
    assert (4, 3, 1) not in sk and (4, 3, 2) not in sk


def test_skeleton_count_matches_trusted_functions():
    """骨架 body 的受信任计数与资源约束一致。"""
    for s in nn.enumerate_skeletons():
        body = nn.build_body(s, (1,) * len(s))
        e = expr_from_dict(body)
        assert _ast_size(e) <= 19
        assert _op_count(e) <= 9
    # 被剔除的两项确实超界
    for s in ((4, 3, 1), (4, 3, 2)):
        body = nn.build_body(s, (1,) * len(s))
        e = expr_from_dict(body)
        assert _ast_size(e) > 19 or _op_count(e) > 9


def test_fit_exact_recovers_true_coefficients():
    # 真图 367 r^4 - 6 r^3 + 1
    pts = [(r, 367 * r**4 - 6 * r**3 + 1) for r in RPOINTS]
    cs = nn.fit_coefficients((4, 3, 0), pts)
    assert cs == (367, -6, 1)


def test_fit_singular_returns_none():
    # 全同 r 导致法方程奇异
    pts = [(0, 1)] * 6
    assert nn.fit_coefficients((1, 0), pts) is None


def test_raw_feature_normalization():
    pts = [(r, 367 * r**4 - 6 * r**3 + 1) for r in RPOINTS]
    x = nn.features_raw(pts)
    assert x.shape == (6,)
    assert abs(float(np.max(np.abs(x))) - 1.0) < 1e-12
    assert x[0] == 1.0


def test_raw_feature_zero_max_raises():
    with pytest.raises(ValueError):
        nn.features_raw([(r, 0) for r in RPOINTS])


def test_interp_feature_vandermonde_exact():
    pts = [(r, 367 * r**4 - 6 * r**3 + 1) for r in RPOINTS]
    cs = nn.vandermonde_coeffs(pts)
    assert cs == (1, 0, 0, -6, 367, 0)  # c0..c5
    phi = nn.features_interp(pts)
    assert phi.shape == (6,)
    assert abs(float(phi.sum()) - 1.0) < 1e-12
    assert phi[4] > 0.9  # quartic 主导


def test_feature_from_evidence_frozen_f1():
    m_values = [367 * r**4 - 6 * r**3 + 1 for r in RPOINTS]
    ev = _mk_evidence({"t": 367}, m_values)
    x = nn.features_from_evidence(ev, mode="raw")
    expected = nn.features_raw(list(zip(RPOINTS, m_values)))
    assert np.allclose(x, expected)
    # 乱序 evidence 仍按 r 升序
    ev_shuffled = tuple(reversed(ev))
    assert np.allclose(nn.features_from_evidence(ev_shuffled, mode="raw"), expected)


def test_feature_from_evidence_rejects_bad_r():
    ev = (
        Evidence("e0", "history", {"r": 0}, {"r": 0, "m": 1, "y": 4}),
        Evidence("e1", "counterexample", {"r": -3}, {"r": -3, "m": 2, "y": 5}),
    )
    with pytest.raises(ValueError):
        nn.features_from_evidence(ev, mode="raw")


def test_model_init_deterministic():
    m1 = nn.Model(64)
    m2 = nn.Model(64)
    for k in m1.params():
        assert np.array_equal(m1.params()[k], m2.params()[k])
    assert nn.model_digest(m1) == nn.model_digest(m2)


def test_model_forward_shape():
    m = nn.Model(16)
    x = np.linspace(-1, 1, 6)
    logits = m.forward(x)
    assert logits.shape == (23,)


def test_model_gradient_matches_numeric():
    m = nn.Model(8)
    x = np.random.default_rng(0).standard_normal(6)
    batch = [(x, [3, 5]), (x * 0.5, [2])]
    loss, grads = m.loss_and_grad(batch)
    eps = 1e-6
    worst = 0.0
    for k, arr in m.params().items():
        num = np.zeros_like(arr)
        it = np.nditer(arr, flags=["multi_index"])
        for _ in it:
            ix = it.multi_index
            old = arr[ix]
            arr[ix] = old + eps
            lp, _ = m.loss_and_grad(batch)
            arr[ix] = old - eps
            lm, _ = m.loss_and_grad(batch)
            arr[ix] = old
            num[ix] = (lp - lm) / (2 * eps)
        worst = max(worst, float(np.max(np.abs(num - grads[k]))))
    assert worst < 1e-6, f"gradient mismatch {worst}"


def test_adam_step_is_nontrivial_and_deterministic():
    m1, m2 = nn.Model(8), nn.Model(8)
    batch = [(np.ones(6), [0]), (-np.ones(6), [22])]
    _, g1 = m1.loss_and_grad(batch)
    _, g2 = m2.loss_and_grad(batch)
    s1, s2 = nn.AdamState(m1), nn.AdamState(m1)
    nn.adam_step(m1, g1, s1, t=1)
    nn.adam_step(m2, g2, s2, t=1)
    assert nn.model_digest(m1) == nn.model_digest(m2)
    assert nn.model_digest(m1) != nn.model_digest(nn.Model(8))


def test_sampling_deterministic_distinct_and_fill():
    probs = np.full(23, 1 / 23)
    a = nn.sample_skeleton_indices(probs, "0870-NN", "Q3-F1-T1")
    b = nn.sample_skeleton_indices(probs, "0870-NN", "Q3-F1-T1")
    assert a == b
    assert len(a) == 3 and len(set(a)) == 3
    # 退化分布：全部质量集中 1 个骨架，补齐到 3 互异
    degenerate = np.zeros(23)
    degenerate[0] = 1.0
    c = nn.sample_skeleton_indices(degenerate, "0870-NN", "Q3-F1-T1")
    assert len(c) == 3 and len(set(c)) == 3


def test_seed_depends_on_namespace_and_task():
    s1 = nn.task_seed("0870-NN", "Q3-F1-T1")
    s2 = nn.task_seed("0870-PRIOR", "Q3-F1-T1")
    s3 = nn.task_seed("0870-NN", "Q3-F1-T2")
    assert len({s1, s2, s3}) == 3
    expect = int.from_bytes(hashlib.sha256(b"0870-NN:Q3-F1-T1").digest()[:8], "big")
    assert s1 == expect


def test_default_path_guard():
    """import nn_propose 与构造模型不得改动 propose 默认绑定。"""
    assert loop_mod._propose_fn is propose


def test_fit_candidate_body_respects_budget():
    pts = [(r, 367 * r**4 - 6 * r**3 + 1) for r in RPOINTS]
    body = nn.fit_candidate_body((4, 3, 0), pts)
    e = expr_from_dict(body)
    assert _ast_size(e) <= 19 and _op_count(e) <= 9
