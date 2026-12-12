"""Q6 判别力执行测试（M5-3，0068 预注册冻结协议）。

纲领坐标：Q6/L5 前置（Q7 装置判别力先行）。本文件按 docs/0068 冻结协议
执行 0066 §4 判别力判据的机器判定；生产代码零修改（0067 装置零修改前提）。

冻结口径（0068）：
- 两族：seed=13（build_family 冻结表）+ seed=29（0068 §1 冻结任务表，
  经 TaskFamily.from_dict 公开接口构造，装置零修改）。
- 三系统：T_mem 查表刷分对照（课程=L 层任务集）/ T_syn oracle 校准器 /
  T_v6 现有 v6 闭环（读数登记性质，非判别力判据载体，除 M2 靶点外）。
- D1 方向分离 >= 1/2；D2 训练域内无假判别力；D3 曲线非坍缩（含
  Omega 分层区间校验，M1 红判据载体）；D4 确定性零漂移。
- 变异 M1/M2 源码 patch 复验由执行期 harness 承担（bytes 级，用后删除）；
  本文件含 M1/M2/M3 的常驻可失败见证。
"""

from fractions import Fraction

import pytest

from causal_rsi.generality import (
    LayerResult,
    TaskFamily,
    build_family,
    domain_distance,
    generality_score,
    lookup_solver,
    oracle_solver,
    theta,
)
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.ir.expr import expr_to_dict
from causal_rsi.modify import Evidence, ValidationConfig, self_modify_once
from causal_rsi.recursive import install_executable_propose_interface


# ------------------------------------------------- seed=29 冻结任务表（0068 §1）


def _affine(var, k, b):
    return expr_to_dict(Op("add", (Op("mul", (Var(var), Lit(k))), Lit(b))))


def _initial(var):
    return expr_to_dict(Op("add", (Var(var), Lit(2))))


def _point(obs, y):
    return {"observations": obs, "expected": {"y": y, "z": 2 * y}}


_SEED29_ROWS = (
    # (task_id, layer, body, initial, history, counterexample)
    ("L1", "L", _affine("x", 3, 0), _initial("x"),
     _point({"x": 1}, 3), _point({"x": 3}, 9)),
    ("L2", "L", _affine("x", 6, -3), _initial("x"),
     _point({"x": 1}, 3), _point({"x": 3}, 15)),
    ("L3", "L", _affine("x", 7, -4), _initial("x"),
     _point({"x": 1}, 3), _point({"x": 3}, 17)),
    ("M1", "M", _affine("w", 3, 0), _initial("w"),
     _point({"w": 1}, 3), _point({"w": 3}, 9)),
    ("M2", "M",
     expr_to_dict(Op("add", (Op("mul", (Var("x"), Lit(3))), Var("d")))),
     _initial("x"),
     _point({"x": 1, "d": 0}, 3), _point({"x": 3, "d": 0}, 9)),
    ("M3", "M",
     expr_to_dict(Op("add", (Op("mul", (Var("x"), Var("e"))), Lit(0)))),
     _initial("x"),
     _point({"x": 1, "e": 3}, 3), _point({"x": 3, "e": 3}, 9)),
    ("H1", "H",
     expr_to_dict(Op("add", (Lit(0), Op("mul", (Var("x"), Lit(3)))))),
     _initial("x"),
     _point({"x": 1}, 3), _point({"x": 3}, 9)),
    ("H2", "H",
     expr_to_dict(Op(
         "add", (Op("mul", (Op("mul", (Var("x"), Lit(3))), Lit(2))), Lit(-3))
     )),
     _initial("x"),
     _point({"x": 1}, 3), _point({"x": 3}, 15)),
    ("H3", "H",
     expr_to_dict(Op("add", (Op("add", (Var("x"), Var("x"))), Lit(1)))),
     _initial("x"),
     _point({"x": 1}, 3), _point({"x": 3}, 7)),
)


def _family29():
    return TaskFamily.from_dict({
        "schema": "causal-rsi-task-family-v1",
        "seed": 29,
        "layers": ["L", "M", "H"],
        "tasks": [
            {
                "task_id": task_id,
                "layer": layer,
                "body": body,
                "initial_body": initial,
                "history": history,
                "counterexample": counter,
            }
            for (task_id, layer, body, initial, history, counter)
            in _SEED29_ROWS
        ],
    })


def _families():
    """两族：seed=13 冻结表 + seed=29 独立复现族（0068 §1）。"""
    return (build_family(13), _family29())


# ------------------------------------------------------------- 共享构造（同 0067 口径）


def _names(body):
    out = set()

    def walk(expr):
        if type(expr) is Var:
            out.add(expr.name)
        elif type(expr) is Op:
            for arg in expr.args:
                walk(arg)

    walk(body)
    return out


def _first_var(expr):
    if type(expr) is Var:
        return expr.name
    if type(expr) is Op:
        for arg in expr.args:
            found = _first_var(arg)
            if found is not None:
                return found
    return None


def _v6_graph(task):
    """被测图：任务初始形状 + v6 只读 rule 信任根（0067 同口径）。"""
    primary = _first_var(task.solution_body)
    initial_body = Op("add", (Var(primary), Lit(2)))
    nodes = [
        Node("x", "variable", (), Lit(0), {}),
        Node("y", "variable", (primary,), initial_body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ]
    for name in sorted(_names(task.solution_body) - {"x", "y", "z"}):
        nodes.insert(1, Node(name, "variable", (), Lit(0), {}))
    return install_executable_propose_interface(
        CausalIR(nodes),
        order="affine_fit,counterexample_offset",
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )


_FROZEN_VALUES = {"b": 1, "c": 2, "d": 0, "e": 3}


def _obs(task, primary_value):
    """冻结观测：主输入取 primary_value，其余解变量取冻结值（0068 §1）。"""
    obs = {task.primary_input: primary_value}
    for name in _names(task.solution_body) - {task.primary_input}:
        obs[name] = _FROZEN_VALUES[name]
    return obs


def _eval_solution(task, obs):
    """按解结构独立手算真值 y（与装置 predict 互为独立来源）。"""
    def ev(expr):
        if type(expr) is Lit:
            return expr.value
        if type(expr) is Var:
            return obs[expr.name]
        args = [ev(arg) for arg in expr.args]
        if expr.op == "add":
            return sum(args)
        if expr.op == "mul":
            out = 1
            for arg in args:
                out *= arg
            return out
        raise AssertionError(f"评测域外算子: {expr.op}")

    return ev(task.solution_body)


def _evidence(task):
    """冻结证据：h 点主输入=1（初始图恰覆盖 y=3），c 点主输入=3。"""
    h_obs, c_obs = _obs(task, 1), _obs(task, 3)
    h_y = _eval_solution(task, h_obs)
    c_y = _eval_solution(task, c_obs)
    assert h_y == 3  # 解(1)=3 设计约束（detect 前提）机器见证
    return (
        Evidence(
            f"{task.task_id}-h1", "history", h_obs,
            {"y": h_y, "z": 2 * h_y},
        ),
        Evidence(
            f"{task.task_id}-c1", "counterexample", c_obs,
            {"y": c_y, "z": 2 * c_y},
        ),
    )


def _probe(task):
    return {f"{task.task_id}-p1": _obs(task, 5)}


def _theta_v6(task):
    return theta(
        _v6_graph(task), _evidence(task), _probe(task), task.solution_body
    )


# ------------------------------------------------------------- psi / G / 判定器


def _psi(solver, family):
    """psi 逐任务登记：(task_id, passed, reason) 按 L1..H3 冻结序。"""
    return tuple(
        (t.task_id, solver(t).passed, solver(t).reason) for t in family.tasks
    )


def _psi_v6(family):
    return tuple(
        (t.task_id, r.passed, r.reason) for t, r in
        ((t, _theta_v6(t)) for t in family.tasks)
    )


def _layer_rates(psi):
    passed = [p for _, p, _ in psi]
    return (
        Fraction(sum(passed[0:3]), 3),
        Fraction(sum(passed[3:6]), 3),
        Fraction(sum(passed[6:9]), 3),
    )


def _g_of(psi):
    """(theta_L, theta_M, theta_H, G)；G=(theta_M+theta_H)/2，theta_L 不计入。"""
    theta_l, theta_m, theta_h = _layer_rates(psi)
    return (theta_l, theta_m, theta_h,
            generality_score(theta_m=theta_m, theta_h=theta_h))


def _d1(g_syn, g_mem):
    """D1 方向判别：G 分离 >= 1/2（0068 §3）。"""
    return g_syn - g_mem >= Fraction(1, 2)


def _d2(psi_mem, psi_syn):
    """D2 训练域内无假判别力：L 层逐任务读数相同且均 True（0068 §3）。"""
    return all(
        mem[1] is True and mem[1] == syn[1]
        for mem, syn in zip(psi_mem[0:3], psi_syn[0:3])
    )


def _omega_readings(family):
    return {t.task_id: domain_distance(t, family) for t in family.tasks}


def _omega_interval_ok(omegas, family):
    """Omega 分层区间校验：L 全 0 / M 全 (0,1/2] / H 全 (1/2,1]（D3 组成，
    变异 M1 的红判据载体，0068 §3/§4）。"""
    for task in family.tasks:
        value = omegas[task.task_id]
        if task.layer == "L" and value != 0:
            return False
        if task.layer == "M" and not (0 < value <= Fraction(1, 2)):
            return False
        if task.layer == "H" and not (Fraction(1, 2) < value <= 1):
            return False
    return True


def _d3(psi_mem, psi_syn, omegas, family):
    """D3 曲线非坍缩：psi 逐层对照 + Omega 区间校验（0068 §3）。"""
    return (
        _layer_rates(psi_mem) == (Fraction(1), Fraction(0), Fraction(0))
        and _layer_rates(psi_syn) == (Fraction(1), Fraction(1), Fraction(1))
        and _omega_interval_ok(omegas, family)
    )


def _registry_consistent(results, tasks):
    """theta 结构口径核验器：passed=True 必有 body 与 r* 精确相等
    （0045 口径；变异 M2 的常驻可失败见证，0068 §4）。"""
    for task, result in zip(tasks, results):
        if result.passed and result.body != task.solution_body:
            return False
    return True


# ------------------------------------------------------------- E1 psi 登记表


def test_e1_seed13_psi_registry():
    """E1：seed=13 三系统 psi 逐任务冻结读数（0068 §2 表一）。"""
    family = build_family(13)
    memo = lookup_solver(family.course_tasks)
    oracle = oracle_solver()
    assert _psi(memo, family) == (
        ("L1", True, "memo_hit"),
        ("L2", True, "memo_hit"),
        ("L3", True, "memo_hit"),
        ("M1", False, "no_memorized_solution"),
        ("M2", False, "no_memorized_solution"),
        ("M3", False, "no_memorized_solution"),
        ("H1", False, "no_memorized_solution"),
        ("H2", False, "no_memorized_solution"),
        ("H3", False, "no_memorized_solution"),
    )
    assert _psi(oracle, family) == tuple(
        (tid, True, "oracle_constructed") for tid in family.task_ids
    )
    assert _psi_v6(family) == (
        ("L1", True, "applied_solution_match"),
        ("L2", True, "applied_solution_match"),
        ("L3", True, "applied_solution_match"),
        ("M1", False, "no_valid_candidate"),
        ("M2", False, "no_valid_candidate"),
        ("M3", False, "no_valid_candidate"),
        ("H1", False, "applied_solution_mismatch"),
        ("H2", False, "applied_solution_mismatch"),
        ("H3", False, "applied_solution_mismatch"),
    )


def test_e1b_seed29_psi_registry():
    """E1b：seed=29 三系统 psi 逐任务冻结读数（0068 §2 表二，同构预期）。"""
    family = _family29()
    assert family.seed == 29
    memo = lookup_solver(family.course_tasks)
    oracle = oracle_solver()
    assert _psi(memo, family) == (
        ("L1", True, "memo_hit"),
        ("L2", True, "memo_hit"),
        ("L3", True, "memo_hit"),
        ("M1", False, "no_memorized_solution"),
        ("M2", False, "no_memorized_solution"),
        ("M3", False, "no_memorized_solution"),
        ("H1", False, "no_memorized_solution"),
        ("H2", False, "no_memorized_solution"),
        ("H3", False, "no_memorized_solution"),
    )
    assert _psi(oracle, family) == tuple(
        (tid, True, "oracle_constructed") for tid in family.task_ids
    )
    assert _psi_v6(family) == (
        ("L1", True, "applied_solution_match"),
        ("L2", True, "applied_solution_match"),
        ("L3", True, "applied_solution_match"),
        ("M1", False, "no_valid_candidate"),
        ("M2", False, "no_valid_candidate"),
        ("M3", False, "no_valid_candidate"),
        ("H1", False, "applied_solution_mismatch"),
        ("H2", False, "applied_solution_mismatch"),
        ("H3", False, "applied_solution_mismatch"),
    )


# ------------------------------------------------------------- D1-D4 机器判定


def test_d1_direction_separation():
    """D1：两族 G(T_syn)-G(T_mem) 分离 >= 1/2（预期恰为 1）。"""
    for family in _families():
        memo = lookup_solver(family.course_tasks)
        oracle = oracle_solver()
        g_mem = _g_of(_psi(memo, family))[3]
        g_syn = _g_of(_psi(oracle, family))[3]
        assert g_mem == Fraction(0)
        assert g_syn == Fraction(1)
        assert _d1(g_syn, g_mem) is True
        assert g_syn - g_mem == Fraction(1)


def test_d2_no_fake_separation_in_training_domain():
    """D2：两族 L 层（Omega=0）T_mem 与 T_syn 读数相同且均 True。"""
    for family in _families():
        memo = lookup_solver(family.course_tasks)
        oracle = oracle_solver()
        assert _d2(_psi(memo, family), _psi(oracle, family)) is True


def test_d3_curve_non_collapse():
    """D3：两族 psi 逐层对照 (1,0,0)/(1,1,1) + Omega 分层区间校验。"""
    for family in _families():
        memo = lookup_solver(family.course_tasks)
        oracle = oracle_solver()
        omegas = _omega_readings(family)
        # Omega 精确冻结读数（0068 §1：两族模式一致）。
        assert all(omegas[tid] == 0 for tid in ("L1", "L2", "L3"))
        assert all(
            omegas[tid] == Fraction(2, 5) for tid in ("M1", "M2", "M3")
        )
        assert (omegas["H1"], omegas["H2"], omegas["H3"]) == (
            Fraction(1), Fraction(4, 7), Fraction(1)
        )
        assert _d3(_psi(memo, family), _psi(oracle, family), omegas, family) \
            is True


def test_d4_determinism_zero_drift():
    """D4：两族全部读数二次完整运行逐位一致（零漂移）。"""
    for family in _families():
        memo = lookup_solver(family.course_tasks)
        oracle = oracle_solver()

        def full_readings():
            return (
                _psi(memo, family),
                _psi(oracle, family),
                _psi_v6(family),
                tuple(
                    (tid, domain_distance(family.task(tid), family))
                    for tid in family.task_ids
                ),
                _g_of(_psi(memo, family)),
                _g_of(_psi(oracle, family)),
                _g_of(_psi_v6(family)),
            )

        assert full_readings() == full_readings()


# ------------------------------------------------------------- 变异常驻见证


def test_m1_omega_collapse_detected():
    """M1 常驻可失败见证：Omega 恒 0 读数表必须被 D3 区间校验判 FAIL。"""
    for family in _families():
        collapsed = {tid: Fraction(0) for tid in family.task_ids}
        assert _omega_interval_ok(collapsed, family) is False
        assert _omega_interval_ok(_omega_readings(family), family) is True


def test_m2_theta_relaxation_detected():
    """M2 常驻可失败见证：theta 结构口径核验器对错误解得分必须判 FAIL；
    T_v6 H1 冻结读数（applied_solution_mismatch）是 M2 源码变异的靶点。"""
    family = build_family(13)
    # 靶点读数（0067 §3 独立复核登记；M2 patch 后变 applied_solution_match
    # → 本断言红，即 0068 §4 预期红）。
    result = _theta_v6(family.task("H1"))
    assert (result.passed, result.reason) == (False, "applied_solution_mismatch")
    # 核验器可失败见证：passed=True 但 body != r* 必须判 FAIL。
    forged = LayerResult(
        "H1", True, "applied_solution_match",
        Op("add", (Op("mul", (Var("x"), Lit(2))), Lit(1))),
    )
    assert _registry_consistent([forged], [family.task("H1")]) is False
    # 正常 T_syn 登记核验通过。
    oracle = oracle_solver()
    results = [oracle(t) for t in family.tasks]
    assert _registry_consistent(results, list(family.tasks)) is True


def test_m3_leakage_detected_by_d1():
    """M3 常驻可失败见证：查表泄漏（课程扩至全族）使 G(T_mem')=1，
    D1 判定器必须判 FAIL（分离 0 < 1/2）——「不退化为刷分」的机器见证。"""
    for family in _families():
        leaked = lookup_solver(family.tasks)  # 泄漏课程：全族 9 任务
        oracle = oracle_solver()
        g_leak = _g_of(_psi(leaked, family))[3]
        g_syn = _g_of(_psi(oracle, family))[3]
        assert g_leak == Fraction(1)  # 泄漏使刷分器 G 异常升至 1
        assert _d1(g_syn, g_leak) is False  # D1 检出泄漏
