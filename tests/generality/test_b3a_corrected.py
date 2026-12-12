"""M5-13 / 0087：B3a 全新留出族与混合轴判别契约。

先实现前红，再纯追加 b3.py；第一层全过前不加入第二层真实迁移测试。
"""
from fractions import Fraction

import pytest

from causal_rsi.generality import (
    LayerResult,
    TaskFamily,
    domain_distance,
    generality_score,
    lookup_solver,
    oracle_solver,
    theta,
)
from causal_rsi.generality.b3 import (
    AXES,
    b3_registry_consistent,
    heldout_axis_labels,
    heldout_axis_vector,
    heldout_narrow_solver,
)
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.ir.expr import expr_to_dict
from causal_rsi.modify import Evidence
from causal_rsi.recursive import install_executable_propose_interface


def _affine(v, k, b):
    return Op("add", (Op("mul", (Var(v), Lit(k))), Lit(b)))


def _offset(v, b):
    return Op("add", (Var(v), Lit(b)))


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
    if seed == 71:
        rows = (
            _row("L1", "L", _affine("x", 14, -11), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 31)),
            _row("L2", "L", _affine("x", 15, -12), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 33)),
            _row("L3", "L", _affine("x", 16, -13), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 35)),
            _row("M1", "M", _affine("w", 8, -5), _offset("w", 2), _point({"w": 1}, 3), _point({"w": 3}, 19)),
            _row("M2", "M", _affine("q", 9, -6), _offset("q", 2), _point({"q": 1}, 3), _point({"q": 3}, 21)),
            _row("M3", "M", _affine("u", 10, -7), _offset("u", 2), _point({"u": 1}, 3), _point({"u": 3}, 23)),
            _row("H1", "H", _mv(4, "x1", -1, "x2"), _mv(1, "x1", 2, "x2"), _point({"x1": 1, "x2": 1}, 3), _point({"x1": 3, "x2": 1}, 11)),
            _row("H2", "H", _mv(2.5, "r", -0.5, "s"), _mv(1, "r", 1, "s"), _point({"r": 1, "s": 1}, 2.0), _point({"r": 3, "s": 1}, 7.0)),
            _row("H3", "H", _offset("x", 3.75), _affine("x", 2, 1.75), _point({"x": 2}, 5.75), _point({"x": 1}, 4.75)),
        )
    elif seed == 73:
        rows = (
            _row("L1", "L", _affine("x", 17, -14), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 37)),
            _row("L2", "L", _affine("x", 18, -15), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 39)),
            _row("L3", "L", _affine("x", 19, -16), _offset("x", 2), _point({"x": 1}, 3), _point({"x": 3}, 41)),
            _row("M1", "M", _affine("w", 11, -8), _offset("w", 2), _point({"w": 1}, 3), _point({"w": 3}, 25)),
            _row("M2", "M", _affine("q", 12, -9), _offset("q", 2), _point({"q": 1}, 3), _point({"q": 3}, 27)),
            _row("M3", "M", _affine("u", 13, -10), _offset("u", 2), _point({"u": 1}, 3), _point({"u": 3}, 29)),
            _row("H1", "H", _mv(5, "u", -2, "v"), _mv(1, "u", 2, "v"), _point({"u": 1, "v": 1}, 3), _point({"u": 3, "v": 1}, 13)),
            _row("H2", "H", _mv(3.5, "t", -1.5, "u"), _mv(1, "t", 1, "u"), _point({"t": 1, "u": 1}, 2.0), _point({"t": 3, "u": 1}, 9.0)),
            _row("H3", "H", _offset("x", 4.25), _affine("x", 2, 2.25), _point({"x": 2}, 6.25), _point({"x": 1}, 5.25)),
        )
    else:
        raise ValueError(f"未冻结的 B3a 更正种子: {seed!r}")
    return TaskFamily.from_dict({
        "schema": "causal-rsi-task-family-v1",
        "seed": seed,
        "layers": ["L", "M", "H"],
        "tasks": list(rows),
    })


def _families():
    return (_family(71), _family(73))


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
    raise AssertionError(expr.op)


def _psi(solver, family):
    return tuple(
        (task.task_id, solver(task).passed, solver(task).reason)
        for task in family.tasks
    )


def _passed(psi):
    return {task_id: passed for task_id, passed, _ in psi if not task_id.startswith("L")}


def _layer_rates(psi):
    passed = [item[1] for item in psi]
    rates = tuple(Fraction(sum(passed[start:start + 3]), 3) for start in (0, 3, 6))
    return rates + (generality_score(theta_m=rates[1], theta_h=rates[2]),)


def _first_layer(seed):
    family = _family(seed)
    labels = heldout_axis_labels(seed)
    solvers = {
        "mem": lookup_solver(family.course_tasks),
        "syn": oracle_solver(),
        "narrow": heldout_narrow_solver(labels, "S"),
    }
    psi = {name: _psi(solver, family) for name, solver in solvers.items()}
    axes = {name: heldout_axis_vector(_passed(values), labels) for name, values in psi.items()}
    omega = tuple(domain_distance(task, family) for task in family.tasks)
    rates = {name: _layer_rates(values) for name, values in psi.items()}
    return {"psi": psi, "axes": axes, "omega": omega, "rates": rates}


def _names_in_order(body):
    out = []

    def walk(expr):
        if type(expr) is Var:
            if expr.name not in out:
                out.append(expr.name)
        elif type(expr) is Op:
            for arg in expr.args:
                walk(arg)

    walk(body)
    return tuple(out)


def _graph(task, kind="v6"):
    names = _names_in_order(task.initial_body)
    nodes = [Node(name, "variable", (), Lit(0), {}) for name in names]
    nodes.extend((
        Node("y", "variable", names, task.initial_body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ))
    kwargs = {"allow_multiplicative_target": True}
    if kind == "v6":
        kwargs.update(covered_counterexample_monotonic=True, affine_target_enabled=True)
    elif kind == "V7":
        kwargs.update(multivariable_target_enabled=True)
    elif kind == "V8":
        kwargs.update(covered_counterexample_monotonic=True, multivariable_target_enabled=True)
    else:
        raise ValueError(kind)
    return install_executable_propose_interface(
        CausalIR(nodes), order="affine_fit,counterexample_offset", **kwargs
    )


def _evidence(task):
    return (
        Evidence(f"{task.task_id}-h1", "history", task.history_observations, task.history_expected),
        Evidence(f"{task.task_id}-c1", "counterexample", task.counterexample_observations, task.counterexample_expected),
    )


def _probe(task):
    names = _names_in_order(task.solution_body)
    observations = {name: 1 for name in names}
    observations[task.primary_input] = 5
    return {f"{task.task_id}-p1": observations}


def test_c0_new_family_constraints_and_exact_omega():
    expected = (Fraction(0),) * 3 + (Fraction(2, 5),) * 3 + (
        Fraction(6, 7), Fraction(6, 7), Fraction(4, 5),
    )
    for family in _families():
        assert family.to_json() == _family(family.seed).to_json()
        assert tuple(domain_distance(task, family) for task in family.tasks) == expected
        for task in family.tasks:
            h_obs = task.history_observations
            c_obs = task.counterexample_observations
            assert _eval(task.initial_body, h_obs) == task.history_expected["y"]
            assert _eval(task.solution_body, h_obs) == task.history_expected["y"]
            assert _eval(task.initial_body, c_obs) != task.counterexample_expected["y"]
            assert _eval(task.solution_body, c_obs) == task.counterexample_expected["y"]


def test_c1_heldout_labels_mixed_axes_and_defensive_copy():
    expected = {
        "M1": ("V",), "M2": ("V",), "M3": ("V",),
        "H1": ("S",), "H2": ("S", "N"), "H3": ("N",),
    }
    for seed in (71, 73):
        labels = heldout_axis_labels(seed)
        assert labels == expected
        labels["H2"] = ("S",)
        assert heldout_axis_labels(seed) == expected
    for bad in (41, 43, 13, 29, "71", None, True):
        with pytest.raises(ValueError):
            heldout_axis_labels(bad)


def test_c2_axis_vector_mixed_membership_and_layout_rejection():
    labels = heldout_axis_labels(71)
    passed = {"M1": True, "M2": True, "M3": True, "H1": True, "H2": False, "H3": False}
    assert heldout_axis_vector(passed, labels) == (Fraction(1), Fraction(1, 2), Fraction(0))
    with pytest.raises(ValueError):
        heldout_axis_vector({key: value for key, value in passed.items() if key != "H2"}, labels)
    with pytest.raises(TypeError):
        heldout_axis_vector(dict(passed, H2=1), labels)
    with pytest.raises(ValueError):
        heldout_axis_vector(passed, {key: ("S",) for key in labels})
    with pytest.raises(ValueError):
        heldout_axis_vector(passed, dict(labels, H2=("S", "S")))
    with pytest.raises(ValueError):
        heldout_axis_vector(passed, dict(labels, H2=("S", "X")))


def test_c3_narrow_solver_pure_axis_scope_and_body_rejection():
    for family in _families():
        solver = heldout_narrow_solver(heldout_axis_labels(family.seed), "S")
        readings = tuple((task.task_id, solver(task).passed, solver(task).reason) for task in family.tasks)
        assert readings == (
            ("L1", True, "oracle_constructed"),
            ("L2", True, "oracle_constructed"),
            ("L3", True, "oracle_constructed"),
            ("M1", False, "no_valid_candidate"),
            ("M2", False, "no_valid_candidate"),
            ("M3", False, "no_valid_candidate"),
            ("H1", True, "oracle_constructed"),
            ("H2", False, "no_valid_candidate"),
            ("H3", False, "no_valid_candidate"),
        )
        with pytest.raises(TypeError):
            solver(family.task("H1"), body=family.task("H1").solution_body)
    with pytest.raises(ValueError):
        heldout_narrow_solver(heldout_axis_labels(71), "X")


def test_bd1_bd2_bd3_calibrator_vectors_and_reproduction():
    for seed in (71, 73):
        reading = _first_layer(seed)
        assert reading["axes"] == {
            "mem": (Fraction(0), Fraction(0), Fraction(0)),
            "syn": (Fraction(1), Fraction(1), Fraction(1)),
            "narrow": (Fraction(0), Fraction(1, 2), Fraction(0)),
        }
        assert reading["psi"]["narrow"][6] == ("H1", True, "oracle_constructed")
        assert all(item[1] is True for item in reading["psi"]["mem"][:3])
        for name in ("mem", "syn", "narrow"):
            independently = tuple(
                Fraction(
                    sum(passed for task_id, passed, _ in reading["psi"][name] if axis in heldout_axis_labels(seed).get(task_id, ())),
                    sum(axis in axes for axes in heldout_axis_labels(seed).values()),
                )
                for axis in AXES
            )
            assert independently == reading["axes"][name]


def test_bd4_first_layer_determinism_and_bm1_mutation_witness():
    for seed in (71, 73):
        assert _first_layer(seed) == _first_layer(seed)
        labels = heldout_axis_labels(seed)
        assert labels["H2"] == ("S", "N")
        passed = {task_id: False for task_id in labels}
        assert heldout_axis_vector(passed, labels) == (Fraction(0), Fraction(0), Fraction(0))


def test_bm3_narrow_leak_mutation_witness():
    for seed in (71, 73):
        reading = _first_layer(seed)
        assert reading["axes"]["narrow"] == (Fraction(0), Fraction(1, 2), Fraction(0))
        assert reading["axes"]["narrow"] != reading["axes"]["syn"]


def test_bm2_theta_relaxation_mutation_witness():
    task = _family(71).task("L1")
    wrong = _affine("x", 14, -10)
    result = theta(_graph(task), _evidence(task), _probe(task), wrong)
    assert result.passed is False
    assert result.reason == "applied_solution_mismatch"


def test_c4_registry_consistency_is_not_vacuous():
    task = _family(71).task("H1")
    good = LayerResult("H1", True, "oracle_constructed", task.solution_body)
    forged = LayerResult("H1", True, "applied_solution_match", _offset("x1", 9))
    assert b3_registry_consistent([good], [task]) is True
    assert b3_registry_consistent([forged], [task]) is False


# ------------------------------------------------- 第二层：首次实测后的读数登记


def _real_once(kind, seed):
    family = _family(seed)
    results = [
        theta(_graph(task, kind), _evidence(task), _probe(task), task.solution_body)
        for task in family.tasks
    ]
    assert b3_registry_consistent(results, family.tasks)
    psi = tuple(
        (task.task_id, result.passed, result.reason)
        for task, result in zip(family.tasks, results)
    )
    labels = heldout_axis_labels(seed)
    return {
        "psi": psi,
        "axes": heldout_axis_vector(_passed(psi), labels),
        "rates": _layer_rates(psi),
        "omega": tuple(domain_distance(task, family) for task in family.tasks),
    }


_EXPECTED_REAL = {
    "v6": {
        "reasons": (
            ("applied_solution_match",) * 6
            + ("propose_failed", "closed_loop_error", "applied_solution_mismatch")
        ),
        "axes": (Fraction(1), Fraction(0), Fraction(0)),
        "rates": (Fraction(1), Fraction(1), Fraction(0), Fraction(1, 2)),
        "verdict": "TRANSFER_NEGATIVE_NARROW_SINGLE_AXIS",
    },
    "V7": {
        "reasons": (
            ("propose_failed",) * 6
            + ("no_valid_candidate", "closed_loop_error", "propose_failed")
        ),
        "axes": (Fraction(0), Fraction(0), Fraction(0)),
        "rates": (Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
        "verdict": "TRANSFER_NEGATIVE_ALL_ZERO",
    },
    "V8": {
        "reasons": (
            ("propose_failed",) * 6
            + ("no_valid_candidate", "closed_loop_error", "propose_failed")
        ),
        "axes": (Fraction(0), Fraction(0), Fraction(0)),
        "rates": (Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
        "verdict": "TRANSFER_NEGATIVE_ALL_ZERO",
    },
}


def _verdict(readings):
    if any(reading["axes"] != readings[0]["axes"] for reading in readings[1:]):
        return "TRANSFER_NEGATIVE_NO_INDEPENDENT_REPRODUCTION"
    if any(reading["psi"] != readings[0]["psi"] for reading in readings[1:]):
        return "TRANSFER_NEGATIVE_NO_INDEPENDENT_REPRODUCTION"
    axes = readings[0]["axes"]
    if all(value > 0 for value in axes):
        return "TRANSFER_POSITIVE_NO_NET_VALUE"
    if not any(value > 0 for value in axes):
        return "TRANSFER_NEGATIVE_ALL_ZERO"
    if sum(value > 0 for value in axes) == 1:
        return "TRANSFER_NEGATIVE_NARROW_SINGLE_AXIS"
    return "TRANSFER_NEGATIVE_PARTIAL_TWO_AXES"


def test_second_layer_frozen_readings_axes_and_family_reproduction():
    for kind, expected in _EXPECTED_REAL.items():
        readings = tuple(_real_once(kind, seed) for seed in (71, 73))
        for reading in readings:
            assert tuple(reason for _, _, reason in reading["psi"]) == expected["reasons"]
            assert reading["axes"] == expected["axes"]
            assert reading["rates"] == expected["rates"]
        assert readings[0] == readings[1]
        assert _verdict(readings) == expected["verdict"]


def test_bd4_second_layer_determinism_and_frozen_verdicts():
    for kind, expected in _EXPECTED_REAL.items():
        for seed in (71, 73):
            assert _real_once(kind, seed) == _real_once(kind, seed)
        readings = tuple(_real_once(kind, seed) for seed in (71, 73))
        assert _verdict(readings) == expected["verdict"]
