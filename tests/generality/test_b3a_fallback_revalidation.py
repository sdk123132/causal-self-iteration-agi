"""0109/0110：V9/V10 单输入回退全新留出族复验与剩余失败边界。"""
from __future__ import annotations

import traceback

from causal_rsi.generality import FamilyTask
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.ir.expr import _canonical_json, expr_to_dict
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
)
from causal_rsi.recursive import install_executable_propose_interface


SEEDS = (107, 109)
SYSTEMS = ("V7", "V8", "V9", "V10")
TASK_IDS = ("O1", "O2", "M1", "A1", "T1", "S1")
OFFSET_ROWS = {
    107: {"O1": ("m", 24, -21, 8, 171), "O2": ("n", 25, -22, 9, 203)},
    109: {"O1": ("j", 26, -23, 10, 237), "O2": ("d", 27, -24, 11, 273)},
}
MULTI_ROWS = {
    107: ("g1", "g2", 8, -5, 14),
    109: ("h1", "h2", 9, -6, 15),
}
AFFINE_ROWS = {
    107: ("c", 5, 3, 7, 3, 10),
    109: ("f", 6, 4, 9, 4, 13),
}
TYPE_ROWS = {107: ("t", 4, 11), 109: ("b", 5, 13)}
STRUCT_ROWS = {107: ("s", 4, 12), 109: ("a", 5, 15)}
TYPE_ERROR = "历史证据 'T1-h1' 在原图未覆盖: ['y', 'z']"
EXPECTED_REASONS = {
    "V7": {
        "O1": "propose_failed", "O2": "propose_failed", "M1": "no_valid_candidate",
        "A1": "propose_failed", "T1": "closed_loop_error", "S1": "propose_failed",
    },
    "V8": {
        "O1": "propose_failed", "O2": "propose_failed", "M1": "no_valid_candidate",
        "A1": "propose_failed", "T1": "closed_loop_error", "S1": "propose_failed",
    },
    "V9": {
        "O1": "applied_solution_match", "O2": "applied_solution_match", "M1": "no_valid_candidate",
        "A1": "propose_failed", "T1": "closed_loop_error", "S1": "applied_solution_mismatch",
    },
    "V10": {
        "O1": "applied_solution_match", "O2": "applied_solution_match", "M1": "no_valid_candidate",
        "A1": "propose_failed", "T1": "closed_loop_error", "S1": "applied_solution_mismatch",
    },
}


def _offset(name, value):
    return Op("add", (Var(name), Lit(value)))


def _affine(name, slope, intercept):
    return Op("add", (Op("mul", (Var(name), Lit(slope))), Lit(intercept)))


def _mv(a, v1, b, v2):
    return Op("add", (
        Op("mul", (Var(v1), Lit(a))),
        Op("mul", (Var(v2), Lit(b))),
    ))


def _point(observations, y):
    return {"observations": observations, "expected": {"y": y, "z": 2 * y}}


def _task(seed, task_id):
    if task_id in ("O1", "O2"):
        name, slope, intercept, xc, yc = OFFSET_ROWS[seed][task_id]
        initial = _offset(name, 2)
        solution = _affine(name, slope, intercept)
        history = _point({name: 1}, 3)
        counterexample = _point({name: xc}, yc)
        layer = "M"
    elif task_id == "M1":
        v1, v2, a, b, yc = MULTI_ROWS[seed]
        initial = _mv(1, v1, 2, v2)
        solution = _mv(a, v1, b, v2)
        history = _point({v1: 1, v2: 1}, 3)
        counterexample = _point({v1: 3, v2: 2}, yc)
        layer = "H"
    elif task_id == "A1":
        name, slope, intercept, solution_b, xc, yc = AFFINE_ROWS[seed]
        initial = _affine(name, slope, intercept)
        solution = _offset(name, solution_b)
        history = _point({name: 1}, 1 + solution_b)
        counterexample = _point({name: xc}, yc)
        layer = "H"
    elif task_id == "T1":
        name, xc, yc = TYPE_ROWS[seed]
        initial = _offset(name, 2)
        # 类型边界在 propose 前终止；解体不进入闭环，也不参与任何评分。
        solution = initial
        history = _point({name: 1}, 3.0)
        counterexample = _point({name: xc}, yc)
        layer = "H"
    elif task_id == "S1":
        name, xc, yc = STRUCT_ROWS[seed]
        initial = _offset(name, 2)
        solution = Op("mul", (Var(name), Lit(3)))
        history = _point({name: 1}, 3)
        counterexample = _point({name: xc}, yc)
        layer = "H"
    else:
        raise ValueError(task_id)
    return FamilyTask(task_id, layer, solution, initial, history, counterexample)


def _tasks(seed):
    return tuple(_task(seed, task_id) for task_id in TASK_IDS)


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


def _probe(task):
    """initial-only：变量顺序与主输入均不得从 solution_body 推导。"""
    names = _names_in_order(task.initial_body)
    observations = {name: 1 for name in names}
    observations[names[0]] = 5
    return {f"{task.task_id}-p1": observations}


def _base_graph(task):
    names = _names_in_order(task.initial_body)
    nodes = [Node(name, "variable", (), Lit(0), {}) for name in names]
    nodes.extend((
        Node("y", "variable", names, task.initial_body, {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ))
    return CausalIR(nodes)


def _graph(task, system):
    if system not in SYSTEMS:
        raise ValueError(system)
    kwargs = {"allow_multiplicative_target": True, "multivariable_target_enabled": True}
    if system in ("V8", "V10"):
        kwargs["covered_counterexample_monotonic"] = True
    if system in ("V9", "V10"):
        kwargs["single_input_fallback_enabled"] = True
    return install_executable_propose_interface(
        _base_graph(task), order="affine_fit,counterexample_offset", **kwargs
    )


def _evidence(task):
    return (
        Evidence(f"{task.task_id}-h1", "history", task.history_observations, task.history_expected),
        Evidence(f"{task.task_id}-c1", "counterexample", task.counterexample_observations, task.counterexample_expected),
    )


def _exception(exc):
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
    }


def _execute(system, seed, task):
    graph = _graph(task, system)
    evidence = _evidence(task)
    probes = _probe(task)
    graph_before = graph.to_json()
    trace = None
    exception = None
    try:
        trace = self_modify_once(
            graph,
            evidence,
            probes,
            enabled=True,
            rollback_after_apply=False,
            allow_rule_modification=True,
            validation_config=ValidationConfig(),
        )
    except (TypeError, ValueError, KeyError) as exc:
        exception = _exception(exc)

    replay_ok = None
    replay_error = None
    if trace is not None:
        try:
            restored = ModificationTrace.from_json(
                trace.to_json(), expected_head_hash=trace.event_log.head_hash
            )
            replayed = replay_modification(
                restored,
                _graph(task, system),
                _evidence(task),
                _probe(task),
                enabled=True,
                rollback_after_apply=False,
                validation_config=ValidationConfig(),
                allow_rule_modification=True,
                expected_head_hash=trace.event_log.head_hash,
            )
            if replayed.to_json() != trace.to_json():
                raise ValueError("replay 返回值漂移")
            replay_ok = True
        except (TypeError, ValueError, KeyError) as exc:
            replay_ok = False
            replay_error = _exception(exc)

    # 仅在 forward/replay 后读取解体作精确结构评分。
    actual_body = None if trace is None else expr_to_dict(trace.final_graph.node("y").body)
    if exception is not None:
        reason = "closed_loop_error"
    elif trace is None:
        raise AssertionError("无异常但缺 trace")
    elif trace.status != "applied":
        reason = trace.status
    elif trace.final_graph.node("y").body == task.solution_body:
        reason = "applied_solution_match"
    else:
        reason = "applied_solution_mismatch"
    propose_failed_error = None
    if trace is not None and trace.status == "propose_failed":
        propose_failed_error = trace.event_log.events[-1].payload.get("error")
    return {
        "system": system,
        "seed": seed,
        "task_id": task.task_id,
        "coarse_reason": reason,
        "expected_0109_reason": EXPECTED_REASONS[system][task.task_id],
        "exception": exception,
        "trace": None if trace is None else trace.to_dict(),
        "candidates": [] if trace is None else [item.to_dict() for item in trace.candidates],
        "validations": [] if trace is None else [item.to_dict() for item in trace.validations],
        "propose_failed_error": propose_failed_error,
        "actual_final_body": actual_body,
        "probe": probes,
        "replay_ok": replay_ok,
        "replay_error": replay_error,
        "input_unchanged": graph.to_json() == graph_before,
    }


def _answer_mutated(task):
    raw = task.to_dict()
    body = Op("add", (task.solution_body, Op("mul", (Var("answer_only_mutation"), Lit(0)))))
    return FamilyTask(task.task_id, task.layer, body, task.initial_body, raw["history"], raw["counterexample"])


def _assert_final_equals_original(record):
    assert record["trace"]["final_graph"] == record["trace"]["original_graph"]


def test_g1_fresh_offset_match_and_legacy_controls_fail():
    for seed in SEEDS:
        for task_id in ("O1", "O2"):
            task = _task(seed, task_id)
            for system in SYSTEMS:
                record = _execute(system, seed, task)
                assert record["coarse_reason"] == EXPECTED_REASONS[system][task_id]
                assert record["replay_ok"] is True
                assert record["input_unchanged"] is True
                if system in ("V7", "V8"):
                    assert record["propose_failed_error"] == "multivariable propose 恰支持 2 输入目标"
                    assert record["candidates"] == []
                    assert record["actual_final_body"] == expr_to_dict(task.initial_body)
                    _assert_final_equals_original(record)
                else:
                    assert record["trace"]["status"] == "applied"
                    assert record["actual_final_body"] == expr_to_dict(task.solution_body)
                    assert record["candidates"][0]["candidate_id"] == "affine_fit"
                    assert record["candidates"][0]["body"] == expr_to_dict(task.solution_body)


def test_g2_multivariable_zero_drift_and_budget_boundary():
    for seed in SEEDS:
        task = _task(seed, "M1")
        pair_values = {("V7", "V9"): [], ("V8", "V10"): []}
        for system in SYSTEMS:
            record = _execute(system, seed, task)
            assert record["coarse_reason"] == "no_valid_candidate"
            assert record["replay_ok"] is True
            assert record["input_unchanged"] is True
            assert len(record["candidates"]) == 1
            assert record["candidates"][0]["body"] == expr_to_dict(task.solution_body)
            gates = record["validations"][0]["gates"]
            assert [gate["passed"] for gate in gates] == [True, True, True, False]
            assert gates[-1]["reason"] == "resource_budget_exceeded"
            detail = gates[-1]["detail"]
            assert detail["ast_nodes"] == {"before": 14, "after": 14, "maximum": 11}
            assert detail["max_node_ast_nodes"] == {"after": 7, "maximum": 5}
            assert detail["op_count"] == {"before": 4, "after": 4, "maximum": 3}
            _assert_final_equals_original(record)
            signature = (
                record["coarse_reason"], record["candidates"],
                [(gate["passed"], gate["reason"]) for gate in gates],
                record["actual_final_body"],
            )
            for pair in pair_values:
                if system in pair:
                    pair_values[pair].append(signature)
        for pair, values in pair_values.items():
            assert len(values) == 2 and values[0] == values[1], pair


def test_g3_affine_initial_scope_remains_rejected():
    for seed in SEEDS:
        task = _task(seed, "A1")
        for system in SYSTEMS:
            record = _execute(system, seed, task)
            assert record["coarse_reason"] == "propose_failed"
            assert record["replay_ok"] is True
            assert record["input_unchanged"] is True
            assert record["candidates"] == []
            assert record["actual_final_body"] == expr_to_dict(task.initial_body)
            _assert_final_equals_original(record)
            expected = (
                "multivariable propose 恰支持 2 输入目标"
                if system in ("V7", "V8")
                else "M1 最小 propose 目标必须为 x + 数值截距"
            )
            assert record["propose_failed_error"] == expected


def test_g4_strict_scalar_type_boundary_without_forged_replay():
    for seed in SEEDS:
        task = _task(seed, "T1")
        for system in SYSTEMS:
            record = _execute(system, seed, task)
            assert record["coarse_reason"] == "closed_loop_error"
            assert record["exception"]["type"] == "ValueError"
            assert record["exception"]["message"] == TYPE_ERROR
            assert record["exception"]["traceback"].endswith(f"ValueError: {TYPE_ERROR}\n")
            assert record["trace"] is None
            assert record["candidates"] == [] and record["validations"] == []
            assert record["actual_final_body"] is None
            assert record["replay_ok"] is None and record["replay_error"] is None
            assert record["input_unchanged"] is True


def test_g5_conservative_structure_scoring_boundary():
    for seed in SEEDS:
        task = _task(seed, "S1")
        name = STRUCT_ROWS[seed][0]
        canonical = expr_to_dict(_affine(name, 3, 0))
        frozen = expr_to_dict(task.solution_body)
        assert canonical != frozen
        for system in SYSTEMS:
            record = _execute(system, seed, task)
            assert record["coarse_reason"] == EXPECTED_REASONS[system]["S1"]
            assert record["replay_ok"] is True
            assert record["input_unchanged"] is True
            if system in ("V9", "V10"):
                assert record["trace"]["status"] == "applied"
                assert record["actual_final_body"] == canonical
                assert record["actual_final_body"] != frozen
                assert record["candidates"][0]["candidate_id"] == "affine_fit"
                assert record["candidates"][0]["body"] == canonical
            else:
                assert record["propose_failed_error"] == "multivariable propose 恰支持 2 输入目标"
                assert record["candidates"] == []
                assert record["actual_final_body"] == expr_to_dict(task.initial_body)
                _assert_final_equals_original(record)


def test_g6_initial_only_probe_and_answer_mutation_cannot_change_trace():
    for seed in SEEDS:
        for task in _tasks(seed):
            names = _names_in_order(task.initial_body)
            expected_probe = {
                f"{task.task_id}-p1": {
                    name: (5 if index == 0 else 1) for index, name in enumerate(names)
                }
            }
            original = _execute("V10", seed, task)
            mutated = _execute("V10", seed, _answer_mutated(task))
            assert original["probe"] == mutated["probe"] == expected_probe
            assert _canonical_json(original["trace"]) == _canonical_json(mutated["trace"])
            assert original["input_unchanged"] is mutated["input_unchanged"] is True
            if task.task_id == "T1":
                assert original["trace"] is mutated["trace"] is None
                assert original["replay_ok"] is mutated["replay_ok"] is None
                assert original["exception"]["message"] == mutated["exception"]["message"] == TYPE_ERROR
            else:
                assert original["trace"] is not None and mutated["trace"] is not None
                assert original["replay_ok"] is mutated["replay_ok"] is True


def test_g7_all_48_records_replay_semantics_and_double_run_determinism():
    records = []
    for system in SYSTEMS:
        for seed in SEEDS:
            for task in _tasks(seed):
                first = _execute(system, seed, task)
                second = _execute(system, seed, task)
                assert _canonical_json(first) == _canonical_json(second)
                assert first["coarse_reason"] == EXPECTED_REASONS[system][task.task_id]
                assert first["input_unchanged"] is True
                if task.task_id == "T1":
                    assert first["trace"] is None and first["replay_ok"] is None
                    assert first["exception"]["message"] == TYPE_ERROR
                else:
                    assert first["trace"] is not None and first["replay_ok"] is True
                records.append(first)
    assert len(records) == 48
    assert sum(record["replay_ok"] is True for record in records) == 40
    assert sum(record["replay_ok"] is None for record in records) == 8
