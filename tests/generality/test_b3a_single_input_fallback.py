"""0107：默认关闭的 V9/V10 单输入 offset 回退组合契约。"""
from __future__ import annotations

import traceback

import pytest

from causal_rsi.generality import FamilyTask
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.ir.expr import _canonical_json, expr_from_dict, expr_to_dict
from causal_rsi.modify import (
    Evidence,
    ModificationTrace,
    ValidationConfig,
    replay_modification,
    self_modify_once,
)
from causal_rsi.recursive import install_executable_propose_interface


SEEDS = (101, 103)
SYSTEMS = ("V7", "V8", "V9", "V10")
TASK_IDS = ("O1", "O2", "M1", "A1")
OFFSET_ROWS = {
    101: {"O1": ("x", 20, -17, 4, 63), "O2": ("w", 21, -18, 5, 87)},
    103: {"O1": ("q", 22, -19, 6, 113), "O2": ("u", 23, -20, 7, 141)},
}
MULTI_ROWS = {
    101: ("x1", "x2", 6, -3, 12),
    103: ("u", "v", 7, -4, 13),
}
AFFINE_ROWS = {
    101: ("x", 3, 1, 3, 3, 6),
    103: ("r", 4, 2, 5, 3, 8),
}
EXPECTED_REASONS = {
    "V7": {"O1": "propose_failed", "O2": "propose_failed", "M1": "no_valid_candidate", "A1": "propose_failed"},
    "V8": {"O1": "propose_failed", "O2": "propose_failed", "M1": "no_valid_candidate", "A1": "propose_failed"},
    "V9": {"O1": "applied_solution_match", "O2": "applied_solution_match", "M1": "no_valid_candidate", "A1": "propose_failed"},
    "V10": {"O1": "applied_solution_match", "O2": "applied_solution_match", "M1": "no_valid_candidate", "A1": "propose_failed"},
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
    """0107 initial-only：主输入也从 initial_body 推导。"""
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
    kwargs = {"allow_multiplicative_target": True}
    if system in ("V7", "V8", "V9", "V10"):
        kwargs["multivariable_target_enabled"] = True
    if system in ("V8", "V10"):
        kwargs["covered_counterexample_monotonic"] = True
    if system in ("V9", "V10"):
        kwargs["single_input_fallback_enabled"] = True
    if system not in SYSTEMS:
        raise ValueError(system)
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
    config = ValidationConfig()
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
            validation_config=config,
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

    # 仅 forward/replay 完成后读取解体作精确结构评分。
    actual_body = None if trace is None else expr_to_dict(trace.final_graph.node("y").body)
    if exception is not None:
        reason = "closed_loop_error"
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
        "expected_0107_reason": EXPECTED_REASONS[system][task.task_id],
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


def test_f1_interface_opt_in_exact_meta_and_legacy_zero_drift():
    task = _task(101, "O1")
    base = _base_graph(task)
    for monotonic, old_meta in ((False, 7), (True, 8)):
        legacy = install_executable_propose_interface(
            base,
            order="affine_fit,counterexample_offset",
            allow_multiplicative_target=True,
            multivariable_target_enabled=True,
            covered_counterexample_monotonic=monotonic,
        )
        explicit_false = install_executable_propose_interface(
            base,
            order="affine_fit,counterexample_offset",
            allow_multiplicative_target=True,
            multivariable_target_enabled=True,
            covered_counterexample_monotonic=monotonic,
            single_input_fallback_enabled=False,
        )
        assert legacy.to_json() == explicit_false.to_json()
        assert legacy.node("propose").meta["version"] == old_meta
    for system, version, monotonic in (("V9", 9, False), ("V10", 10, True)):
        meta = _graph(task, system).node("propose").meta
        assert meta == {
            "interface": "propose", "read_only": False,
            "semantics": "ordered_template_v2", "version": version,
            "multivariable_target_enabled": True,
            "single_input_fallback_enabled": True,
            **({"covered_counterexample_monotonic": True} if monotonic else {}),
        }
    with pytest.raises(ValueError):
        install_executable_propose_interface(base, allow_multiplicative_target=True, single_input_fallback_enabled=True)
    with pytest.raises(TypeError):
        install_executable_propose_interface(
            base, allow_multiplicative_target=True,
            multivariable_target_enabled=True, single_input_fallback_enabled=1,
        )
    with pytest.raises(ValueError):
        install_executable_propose_interface(
            base, allow_multiplicative_target=True, affine_target_enabled=True,
            multivariable_target_enabled=True, single_input_fallback_enabled=True,
        )


def test_f2_offset_fallback_matches_and_legacy_controls_fail():
    for seed in SEEDS:
        for task_id in ("O1", "O2"):
            task = _task(seed, task_id)
            for system in SYSTEMS:
                record = _execute(system, seed, task)
                assert record["replay_ok"] is True
                assert record["coarse_reason"] == EXPECTED_REASONS[system][task_id]
                if system in ("V7", "V8"):
                    assert record["propose_failed_error"] == "multivariable propose 恰支持 2 输入目标"
                    assert record["candidates"] == []
                    assert record["actual_final_body"] == expr_to_dict(task.initial_body)
                else:
                    assert record["trace"]["status"] == "applied"
                    assert record["actual_final_body"] == expr_to_dict(task.solution_body)
                    assert record["candidates"][0]["candidate_id"] == "affine_fit"
                    assert record["candidates"][0]["body"] == expr_to_dict(task.solution_body)


def test_f3_multivariable_control_zero_drift_and_budget_floor():
    for seed in SEEDS:
        task = _task(seed, "M1")
        pair_values = {("V7", "V9"): [], ("V8", "V10"): []}
        for system in SYSTEMS:
            record = _execute(system, seed, task)
            assert record["coarse_reason"] == "no_valid_candidate"
            assert record["replay_ok"] is True
            assert len(record["candidates"]) == 1
            assert record["candidates"][0]["body"] == expr_to_dict(task.solution_body)
            gates = record["validations"][0]["gates"]
            assert [gate["passed"] for gate in gates] == [True, True, True, False]
            assert gates[-1]["reason"] == "resource_budget_exceeded"
            detail = gates[-1]["detail"]
            assert detail["ast_nodes"] == {"before": 14, "after": 14, "maximum": 11}
            assert detail["max_node_ast_nodes"] == {"after": 7, "maximum": 5}
            assert detail["op_count"] == {"before": 4, "after": 4, "maximum": 3}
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


def test_f4_affine_initial_scope_remains_rejected():
    for seed in SEEDS:
        task = _task(seed, "A1")
        for system in SYSTEMS:
            record = _execute(system, seed, task)
            assert record["coarse_reason"] == "propose_failed"
            assert record["replay_ok"] is True
            assert record["candidates"] == []
            assert record["actual_final_body"] == expr_to_dict(task.initial_body)
            expected = (
                "multivariable propose 恰支持 2 输入目标"
                if system in ("V7", "V8")
                else "M1 最小 propose 目标必须为 x + 数值截距"
            )
            assert record["propose_failed_error"] == expected


def test_f5_initial_only_probe_and_answer_mutation_cannot_change_trace():
    for seed in SEEDS:
        for task in _tasks(seed):
            names = _names_in_order(task.initial_body)
            expected_probe = {f"{task.task_id}-p1": {name: (5 if index == 0 else 1) for index, name in enumerate(names)}}
            original = _execute("V10", seed, task)
            mutated = _execute("V10", seed, _answer_mutated(task))
            assert original["probe"] == mutated["probe"] == expected_probe
            assert _canonical_json(original["trace"]) == _canonical_json(mutated["trace"])
            assert original["replay_ok"] is mutated["replay_ok"] is True
            assert original["input_unchanged"] is mutated["input_unchanged"] is True


def test_f6_all_records_replay_and_double_run_determinism():
    for system in SYSTEMS:
        for seed in SEEDS:
            for task in _tasks(seed):
                first = _execute(system, seed, task)
                second = _execute(system, seed, task)
                assert _canonical_json(first) == _canonical_json(second)
                assert first["coarse_reason"] == EXPECTED_REASONS[system][task.task_id]
                assert first["trace"] is not None
                assert first["replay_ok"] is True
                assert first["input_unchanged"] is True
