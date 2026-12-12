"""B3a 跨轴迁移判别装置（M5-11；0081/0082 冻结协议）。

纲领坐标：Q6 前置/L2。当前首段只包含 b3 组件契约与冻结任务族构造；
第一层 BD/BM 先于第二层 v6/V7/V8 真实系统开放测量。
"""

from fractions import Fraction

import pytest

from causal_rsi.generality import LayerResult, TaskFamily
from causal_rsi.generality.b3 import (
    AXES,
    axis_vector,
    b3_axis_labels,
    b3_registry_consistent,
    narrow_solver,
)
from causal_rsi.ir import Lit, Op, Var
from causal_rsi.ir.expr import expr_to_dict


def _affine(var, k, b):
    return Op("add", (Op("mul", (Var(var), Lit(k))), Lit(b)))


def _offset(var, b):
    return Op("add", (Var(var), Lit(b)))


def _mulc(var, k):
    return Op("mul", (Var(var), Lit(k)))


def _mv(a, v1, b, v2):
    return Op("add", (Op("mul", (Var(v1), Lit(a))), Op("mul", (Var(v2), Lit(b)))))


def _point(obs, y):
    return {"observations": obs, "expected": {"y": y, "z": 2 * y}}


def _row(task_id, layer, solution, initial, history, counterexample):
    return {
        "task_id": task_id,
        "layer": layer,
        "body": expr_to_dict(solution),
        "initial_body": expr_to_dict(initial),
        "history": history,
        "counterexample": counterexample,
    }


def _family(seed):
    """0082 §1 的 seed=41/43 冻结任务表；不扩张 build_family 的生产种子表。"""
    if seed == 41:
        rows = (
            _row("L1", "L", _affine("x", 8, -5), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 19)),
            _row("L2", "L", _affine("x", 9, -6), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 21)),
            _row("L3", "L", _affine("x", 10, -7), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 23)),
            _row("M1", "M", _affine("w", 5, -2), _offset("w", 2), _point({"w": 1}, 3), _point({"w": 3}, 13)),
            _row("M2", "M", _offset("x", 2.75), _affine("x", 2, -0.25), _point({"x": 3}, 5.75), _point({"x": 1}, 3.75)),
            _row("M3", "M", _affine("q", 6, -3), _offset("q", 2), _point({"q": 1}, 3), _point({"q": 3}, 15)),
            _row("H1", "H", _mv(2, "x1", 1, "x2"), _mv(1, "x1", 2, "x2"), _point({"x1": 1, "x2": 1}, 3), _point({"x1": 3, "x2": 1}, 7)),
            _row("H2", "H", _mv(3, "u", -1, "v"), _mv(1, "u", 1, "v"), _point({"u": 1, "v": 1}, 2), _point({"u": 3, "v": 1}, 8)),
            _row("H3", "H", _mulc("x", 2.5), _offset("x", 1.5), _point({"x": 1}, 2.5), _point({"x": 3}, 7.5)),
        )
    elif seed == 43:
        rows = (
            _row("L1", "L", _affine("x", 11, -8), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 25)),
            _row("L2", "L", _affine("x", 12, -9), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 27)),
            _row("L3", "L", _affine("x", 13, -10), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 29)),
            _row("M1", "M", _affine("w", 7, -4), _offset("w", 2), _point({"w": 1}, 3), _point({"w": 3}, 17)),
            _row("M2", "M", _offset("x", 3.25), _affine("x", 2, -0.5), _point({"x": 3.75}, 7.0), _point({"x": 1}, 4.25)),
            _row("M3", "M", _affine("q", 8, -5), _offset("q", 2), _point({"q": 1}, 3), _point({"q": 3}, 19)),
            _row("H1", "H", _mv(3, "x1", 2, "x2"), _mv(1, "x1", 4, "x2"), _point({"x1": 1, "x2": 1}, 5), _point({"x1": 3, "x2": 1}, 11)),
            _row("H2", "H", _mv(2, "r", 3, "s"), _mv(1, "r", 4, "s"), _point({"r": 1, "s": 1}, 5), _point({"r": 3, "s": 1}, 9)),
            _row("H3", "H", _mulc("x", 1.25), _offset("x", 0.25), _point({"x": 1}, 1.25), _point({"x": 3}, 3.75)),
        )
    else:
        raise ValueError(f"未冻结的 B3 种子: {seed!r}")
    return TaskFamily.from_dict({
        "schema": "causal-rsi-task-family-v1",
        "seed": seed,
        "layers": ["L", "M", "H"],
        "tasks": list(rows),
    })


def _families():
    return (_family(41), _family(43))


def _eval(expr, obs):
    if type(expr) is Lit:
        return expr.value
    if type(expr) is Var:
        return obs[expr.name]
    values = [_eval(arg, obs) for arg in expr.args]
    if expr.op == "add":
        return sum(values)
    if expr.op == "mul":
        out = 1
        for value in values:
            out *= value
        return out
    raise AssertionError(f"评测域外算子: {expr.op}")


def test_c0_frozen_family_design_constraints_and_determinism():
    for family in _families():
        assert family.task_ids == ("L1", "L2", "L3", "M1", "M2", "M3", "H1", "H2", "H3")
        assert family.to_json() == _family(family.seed).to_json()
        for task in family.tasks:
            h_obs = task.history_observations
            c_obs = task.counterexample_observations
            h_y = task.history_expected["y"]
            c_y = task.counterexample_expected["y"]
            assert _eval(task.initial_body, h_obs) == h_y
            assert _eval(task.solution_body, h_obs) == h_y
            assert _eval(task.initial_body, c_obs) != c_y
            assert _eval(task.solution_body, c_obs) == c_y


def test_c1_axes_and_frozen_labels_defensive_copy():
    assert AXES == ("V", "S", "N")
    expected = {"M1": "V", "M2": "N", "M3": "V", "H1": "S", "H2": "S", "H3": "N"}
    for seed in (41, 43):
        labels = b3_axis_labels(seed)
        assert labels == expected
        assert tuple(labels[axis] for axis in ("M1", "M3")) == ("V", "V")
        labels["M1"] = "S"
        assert b3_axis_labels(seed) == expected
    for bad in (13, 29, "41", None, True):
        with pytest.raises(ValueError):
            b3_axis_labels(bad)


def test_c2_axis_vector_grouping_and_layout_rejection():
    labels = b3_axis_labels(41)
    passed = {"M1": True, "M3": True, "H1": True, "H2": False, "M2": False, "H3": False}
    assert axis_vector(passed, labels) == (Fraction(1), Fraction(1, 2), Fraction(0))
    with pytest.raises(ValueError):
        axis_vector({key: value for key, value in passed.items() if key != "M1"}, labels)
    with pytest.raises(TypeError):
        axis_vector(dict(passed, M1=1), labels)
    with pytest.raises(ValueError):
        axis_vector(passed, {key: "S" for key in labels})


def test_c3_narrow_solver_frozen_scope_and_body_rejection():
    for family in _families():
        solver = narrow_solver(b3_axis_labels(family.seed), "S")
        readings = tuple((task.task_id, solver(task).passed, solver(task).reason) for task in family.tasks)
        assert readings == (
            ("L1", True, "oracle_constructed"),
            ("L2", True, "oracle_constructed"),
            ("L3", True, "oracle_constructed"),
            ("M1", False, "no_valid_candidate"),
            ("M2", False, "no_valid_candidate"),
            ("M3", False, "no_valid_candidate"),
            ("H1", True, "oracle_constructed"),
            ("H2", True, "oracle_constructed"),
            ("H3", False, "no_valid_candidate"),
        )
        with pytest.raises(TypeError):
            solver(family.task("H1"), body=family.task("H1").solution_body)
    with pytest.raises(ValueError):
        narrow_solver(b3_axis_labels(41), "X")


def test_c4_registry_consistency_is_not_vacuous():
    task = _family(41).task("H1")
    good = LayerResult("H1", True, "oracle_constructed", task.solution_body)
    forged = LayerResult("H1", True, "applied_solution_match", _offset("x1", 9))
    assert b3_registry_consistent([good], [task]) is True
    assert b3_registry_consistent([forged], [task]) is False
