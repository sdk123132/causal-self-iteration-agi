"""0085 B3b：直接 M1 vs 递归路径的完整动态成本测量。

生产机制零修改。DWU 只观测 src/causal_rsi 的 Python 行与 native c_call；
每次 forward 均配独立受信 replay，目标解体只在运行结束后评分。
"""

from functools import lru_cache
import json
from pathlib import Path
import sys
import time

import pytest

import causal_rsi
from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.modify import (
    CandidatePatch,
    Evidence,
    ModificationTrace,
    ValidationConfig,
    detect,
    propose,
    replay_modification,
    self_modify_once,
    variable_projection,
)
from causal_rsi.modify.validate import predict_call_count, reset_predict_counter
from causal_rsi.reason import predict
from causal_rsi.recursive import install_executable_propose_interface

OLD = "counterexample_offset,affine_fit"
NEW = "affine_fit,counterexample_offset"
STAGES = ("propose", "predict", "validate", "apply", "loop_overhead", "replay")
SRC_ROOT = str(Path(causal_rsi.__file__).resolve().parent).replace("\\", "/") + "/"
_PROJECT_FILE_CACHE = {}
EXPECTED_BUDGET = {
    "max_total_ast_nodes": 11,
    "max_node_ast_nodes": 5,
    "max_total_ops": 3,
}
# 0085 §5 第 4 步首次测量后的读数登记；不是净收益方向预期。
# 0328 重登记：基础 replay 入口恢复契约每 replay 增加 55 行计数，其余阶段与净差不变。
# 0363 重登记：数值覆盖比较只改变 validate/loop_overhead 分桶，六阶段总和与净差不变。
# 0442 重登记：V12 dispatch 与 strict-meta 检查改变 propose/replay 行计数；语义与确定性断言不变。
# 0852 重登记：多解弃权 schema/策略标记与结构检查改变 loop/replay 行计数；
# 默认 trace JSON、任务、签名和判据不变。这里只登记执行行数，不表示质量或净收益变化。
# 0887 重登记（P-2 四关收紧，docs/0881 §2 两处编辑）：validate.py 的 history 分支
# 由单条 if 改为多行块并新增 history_not_explained 分支，反例分支去掉 monotonic 前置。
# 执行行数随之变化，三族 propose/predict/apply 与全部 secondary 计数、轮次状态、
# 签名与确定性判据均不变。旧值→新值（direct / recursive）：
#   D    validate 2082→2087 / 9265→9285；loop_overhead 288079→288081 / 998335→998342；
#        replay 576977→576984 / 1650933→1650960；total 894625→894639 / 2709837→2709891；
#        delta 1815212→1815252。
#   H61  validate 4245→4255 / 11445→11470；loop_overhead 586372→586376 / 1322907→1322916；
#        replay 1165489→1165503 / 2291854→2291888；total 1813383→1813411 / 3707385→3707453；
#        delta 1894002→1894042。
#   H67  与 H61 逐项相同（同任务形状同轮次）。
# 这里只登记执行行数，不表示质量或净收益变化。
EXPECTED_COSTS = {
    "D": {
        "direct": {"propose": 21025, "predict": 6446, "validate": 2087, "apply": 16, "loop_overhead": 288081, "replay": 576984, "total": 894639},
        "recursive": {"propose": 24933, "predict": 26339, "validate": 9285, "apply": 32, "loop_overhead": 998342, "replay": 1650960, "total": 2709891},
        "delta": 1815252,
    },
    "H61": {
        "direct": {"propose": 43981, "predict": 13264, "validate": 4255, "apply": 32, "loop_overhead": 586376, "replay": 1165503, "total": 1813411},
        "recursive": {"propose": 47974, "predict": 33157, "validate": 11470, "apply": 48, "loop_overhead": 1322916, "replay": 2291888, "total": 3707453},
        "delta": 1894042,
    },
    "H67": {
        "direct": {"propose": 43981, "predict": 13264, "validate": 4255, "apply": 32, "loop_overhead": 586376, "replay": 1165503, "total": 1813411},
        "recursive": {"propose": 47974, "predict": 33157, "validate": 11470, "apply": 48, "loop_overhead": 1322916, "replay": 2291888, "total": 3707453},
        "delta": 1894042,
    },
}


def _graph(order=OLD):
    return install_executable_propose_interface(
        CausalIR([
            Node("x", "variable", (), Lit(0), {}),
            Node("y", "variable", ("x",), Op("add", (Var("x"), Lit(5))), {}),
            Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(3))), {}),
        ]),
        order=order,
        allow_multiplicative_target=True,
        covered_counterexample_monotonic=True,
        affine_target_enabled=True,
    )


def _task(task_id, k, b):
    target = Op("add", (Op("mul", (Var("x"), Lit(k))), Lit(b)))
    c_y = 5 * k + b
    return {
        "task_id": task_id,
        "target": target,
        "evidence": (
            Evidence(f"{task_id}-h", "history", {"x": 2}, {"y": 7, "z": 21}),
            Evidence(f"{task_id}-c", "counterexample", {"x": 5}, {"y": c_y, "z": 3 * c_y}),
        ),
        "probes": {f"{task_id}-p": {"x": 4}},
        "probe_y": 4 * k + b,
    }


FAMILIES = {
    "D": (_task("D-T1", 2, 3),),
    "H61": (_task("H61-T1", 4, -1), _task("H61-T2", 7, -7)),
    "H67": (_task("H67-T1", 3, 1), _task("H67-T2", 9, -11)),
}


def _is_project_frame(frame):
    filename = frame.f_code.co_filename
    cached = _PROJECT_FILE_CACHE.get(filename)
    if cached is None:
        cached = filename.replace("\\", "/").startswith(SRC_ROOT)
        _PROJECT_FILE_CACHE[filename] = cached
    return cached


def _bucket(frame, mode, cache):
    if mode in ("propose", "replay"):
        return mode
    filename = frame.f_code.co_filename
    cached = cache.get(filename)
    if cached is not None:
        return cached
    name = filename.replace("\\", "/")
    # 0085 §2.2 按实际执行代码所属模块归集；validate 内 reason.* 仍属 predict。
    if "/modify/apply.py" in name:
        result = "apply"
    elif "/modify/validate.py" in name or "/modify/patch.py" in name:
        result = "validate"
    elif "/modify/propose.py" in name or "/modify/rule.py" in name:
        result = "propose"
    elif "/reason/" in name or "/modify/detect.py" in name:
        result = "predict"
    else:
        result = "loop_overhead"
    cache[filename] = result
    return result


def _measure(function, mode, observe=True):
    costs = {stage: 0 for stage in STAGES}
    if not observe:
        started = time.perf_counter()
        result = function()
        return result, costs, time.perf_counter() - started

    bucket_cache = {}

    def tracer(frame, event, arg):
        if event == "line" and _is_project_frame(frame):
            costs[_bucket(frame, mode, bucket_cache)] += 1
        return tracer

    def profiler(frame, event, arg):
        if event == "c_call" and _is_project_frame(frame):
            costs[_bucket(frame, mode, bucket_cache)] += 1

    old_trace, old_profile = sys.gettrace(), sys.getprofile()
    started = time.perf_counter()
    try:
        sys.setprofile(profiler)
        sys.settrace(tracer)
        result = function()
    finally:
        sys.settrace(old_trace)
        sys.setprofile(old_profile)
    return result, costs, time.perf_counter() - started


def _candidate_info(reference, evidence):
    """只读共同候选信息包；签名故意不接收 expected/target body。"""
    gaps = detect(reference, evidence)
    result = {}
    for order in (OLD, NEW):
        graph = install_executable_propose_interface(
            CausalIR.from_json(reference.to_json()),
            order=order,
            allow_multiplicative_target=True,
            covered_counterexample_monotonic=True,
            affine_target_enabled=True,
        )
        candidates = list(propose(graph, gaps, evidence))
        candidates.append(CandidatePatch(
            "prefer_first_valid_affine_fit", "propose", Lit(NEW)
        ))
        result[order] = [candidate.to_dict() for candidate in candidates]
    return result


def _candidate_info_from_current(current, evidence):
    # variable_projection 是共同 CandidateInfo 的必要输入构造，计入同一测量区。
    reference = variable_projection(current)
    return _candidate_info(reference, evidence)


def _add_costs(destination, addition, stage=None):
    for name in STAGES:
        destination[name] += addition[name] if stage is None else (
            addition[name] if name == stage else 0
        )


def _replay(trace, trusted, task, recursive):
    restored = ModificationTrace.from_json(
        trace.to_json(), expected_head_hash=trace.event_log.head_hash
    )
    return replay_modification(
        restored,
        trusted,
        task["evidence"],
        task["probes"],
        enabled=True,
        rollback_after_apply=False,
        allow_rule_modification=recursive,
        validation_config=ValidationConfig(),
        expected_head_hash=trace.event_log.head_hash,
    )


def _run_arm(tasks, recursive, observe=True, include_replay=True):
    current = _graph(OLD)
    totals = {stage: 0 for stage in STAGES}
    records = []
    all_trace_json = []
    secondary_forward = []
    secondary_replay = []
    wall = 0.0
    for task in tasks:
        info, info_cost, info_wall = _measure(
            lambda: _candidate_info_from_current(current, task["evidence"]),
            "propose",
            observe,
        )
        wall += info_wall
        _add_costs(totals, info_cost)
        info_json = json.dumps(info, sort_keys=True, ensure_ascii=False)
        task_rounds = []
        for _ in range(2):  # 固定预算：每任务每臂恰 2 forward + 2 replay。
            before = current
            config = ValidationConfig()
            assert config.to_dict() == EXPECTED_BUDGET
            reset_predict_counter()
            forward, forward_cost, forward_wall = _measure(
                lambda: self_modify_once(
                    before,
                    task["evidence"],
                    task["probes"],
                    enabled=True,
                    rollback_after_apply=False,
                    allow_rule_modification=recursive,
                    validation_config=config,
                ),
                "forward",
                observe,
            )
            wall += forward_wall
            forward_predicts = predict_call_count()
            secondary_forward.append(forward_predicts)
            assert all(
                candidate.to_dict() in info[OLD if recursive is False else _order_of(before)]
                for candidate in forward.candidates
            )
            replay_cost = {stage: 0 for stage in STAGES}
            replay_predicts = 0
            replay_wall = 0.0
            if include_replay:
                reset_predict_counter()
                replayed, replay_cost, replay_wall = _measure(
                    lambda: _replay(forward, before, task, recursive),
                    "replay",
                    observe,
                )
                replay_predicts = predict_call_count()
                assert replayed.to_json() == forward.to_json()
            secondary_replay.append(replay_predicts)
            wall += replay_wall
            _add_costs(totals, forward_cost)
            _add_costs(totals, replay_cost)
            next_current, transfer_cost, transfer_wall = _measure(
                lambda: forward.final_graph,
                "forward",
                observe,
            )
            wall += transfer_wall
            _add_costs(totals, transfer_cost)
            task_rounds.append({
                "task_id": task["task_id"],
                "status": forward.status,
                "forward_cost": forward_cost,
                "replay_cost": replay_cost,
                "transfer_cost": transfer_cost,
                "replay_executed": include_replay,
                "forward_predicts": forward_predicts,
                "replay_predicts": replay_predicts,
                "candidate_ids": [c.candidate_id for c in forward.candidates],
            })
            all_trace_json.append(forward.to_json())
            current = next_current
        assert current.node("y").body == task["target"]
        assert predict(variable_projection(current), {"x": 4}).values["y"] == task["probe_y"]
        records.append({
            "task_id": task["task_id"],
            "info": info,
            "info_json": info_json,
            "info_cost": info_cost,
            "rounds": task_rounds,
            "final_projection": variable_projection(current).to_json(),
        })
    return {
        "totals": totals,
        "total": sum(totals.values()),
        "records": records,
        "trace_json": all_trace_json,
        "secondary_forward": secondary_forward,
        "secondary_replay": secondary_replay,
        "wall": wall,
        "final_graph": current.to_json(),
    }


def _order_of(graph):
    return graph.node("propose").body.value


def _signature(arm):
    return {
        "totals": arm["totals"],
        "total": arm["total"],
        "records": arm["records"],
        "trace_json": arm["trace_json"],
        "secondary_forward": arm["secondary_forward"],
        "secondary_replay": arm["secondary_replay"],
        "final_graph": arm["final_graph"],
    }


@lru_cache(maxsize=None)
def _run_pair(family_name, observe=True, include_replay=True):
    tasks = FAMILIES[family_name]
    direct = _run_arm(tasks, False, observe, include_replay)
    recursive = _run_arm(tasks, True, observe, include_replay)
    assert [r["info_json"] for r in direct["records"]] == [
        r["info_json"] for r in recursive["records"]
    ]
    assert [r["final_projection"] for r in direct["records"]] == [
        r["final_projection"] for r in recursive["records"]
    ]
    return {"direct": direct, "recursive": recursive}


def _summary(pair):
    direct, recursive = pair["direct"], pair["recursive"]
    return {
        "direct_totals": direct["totals"],
        "recursive_totals": recursive["totals"],
        "direct_total": direct["total"],
        "recursive_total": recursive["total"],
        "delta": recursive["total"] - direct["total"],
        "direct_rounds": [r for t in direct["records"] for r in t["rounds"]],
        "recursive_rounds": [r for t in recursive["records"] for r in t["rounds"]],
        "direct_wall": direct["wall"],
        "recursive_wall": recursive["wall"],
    }


def _print_summary(name, pair):
    print(f"B3B_SUMMARY {name} {json.dumps(_summary(pair), sort_keys=True, ensure_ascii=False)}")


def _assert_registered_costs(name, pair):
    expected = EXPECTED_COSTS[name]
    for arm_name in ("direct", "recursive"):
        arm = pair[arm_name]
        assert arm["totals"] == {
            stage: expected[arm_name][stage] for stage in STAGES
        }
        assert arm["total"] == expected[arm_name]["total"]
    assert pair["recursive"]["total"] - pair["direct"]["total"] == expected["delta"]


def _assert_common_contract(pair):
    direct, recursive = pair["direct"], pair["recursive"]
    for arm in (direct, recursive):
        assert arm["total"] == sum(arm["totals"].values())
        if arm is direct or arm is recursive:
            assert arm["totals"]["propose"] > 0
            assert arm["totals"]["predict"] > 0
            assert arm["totals"]["validate"] > 0
            assert arm["totals"]["apply"] > 0
            assert arm["totals"]["loop_overhead"] > 0
            assert arm["totals"]["replay"] > 0
        assert len(arm["secondary_replay"]) == len(arm["secondary_forward"])
        assert all(
            round_reading["replay_executed"]
            and round_reading["replay_cost"]["replay"] > 0
            for task in arm["records"] for round_reading in task["rounds"]
        )
    assert recursive["total"] - direct["total"] == (
        sum(recursive["totals"].values()) - sum(direct["totals"].values())
    )


def test_d_calibration_full_cost_registry():
    pair = _run_pair("D")
    _assert_common_contract(pair)
    _assert_registered_costs("D", pair)
    assert pair["direct"]["secondary_forward"] == [30, 0]
    assert pair["recursive"]["secondary_forward"] == [100, 30]
    assert pair["direct"]["secondary_replay"] == [30, 0]
    assert pair["recursive"]["secondary_replay"] == [100, 30]
    assert [r["status"] for r in pair["direct"]["records"][0]["rounds"]] == ["applied", "no_gap"]
    assert [r["status"] for r in pair["recursive"]["records"][0]["rounds"]] == ["applied", "applied"]
    _print_summary("D", pair)


def test_h61_holdout_net_value_and_determinism():
    pair = _run_pair("H61")
    _assert_common_contract(pair)
    _assert_registered_costs("H61", pair)
    _print_summary("H61", pair)
    repeated = _run_arm(FAMILIES["H61"], False) , _run_arm(FAMILIES["H61"], True)
    assert _signature(pair["direct"]) == _signature(repeated[0])
    assert _signature(pair["recursive"]) == _signature(repeated[1])


def test_h67_holdout_net_value_and_determinism():
    pair = _run_pair("H67")
    _assert_common_contract(pair)
    _assert_registered_costs("H67", pair)
    _print_summary("H67", pair)
    repeated = _run_arm(FAMILIES["H67"], False) , _run_arm(FAMILIES["H67"], True)
    assert _signature(pair["direct"]) == _signature(repeated[0])
    assert _signature(pair["recursive"]) == _signature(repeated[1])


def test_cost_observer_mutations_and_semantic_neutrality():
    observed = _run_pair("D")
    counter_off = _run_pair("D", observe=False)
    assert counter_off["direct"]["total"] == 0
    assert counter_off["recursive"]["total"] == 0
    assert observed["direct"]["total"] > 0
    assert observed["recursive"]["total"] > 0
    with pytest.raises(AssertionError):
        _assert_common_contract(counter_off)
    assert _signature(observed["direct"])["trace_json"] == _signature(counter_off["direct"])["trace_json"]
    assert _signature(observed["recursive"])["trace_json"] == _signature(counter_off["recursive"])["trace_json"]
    assert observed["direct"]["final_graph"] == counter_off["direct"]["final_graph"]
    assert observed["recursive"]["final_graph"] == counter_off["recursive"]["final_graph"]

    no_replay = _run_pair("D", include_replay=False)
    assert len(no_replay["direct"]["secondary_replay"]) == len(no_replay["direct"]["secondary_forward"])
    assert set(no_replay["direct"]["secondary_replay"]) == {0}
    assert no_replay["direct"]["total"] < observed["direct"]["total"]
    assert no_replay["recursive"]["total"] < observed["recursive"]["total"]
    # M-REPLAY 检测器：replay 未执行且 replay DWU=0，共同契约必须实际判红。
    assert not all(count > 0 for count in no_replay["direct"]["secondary_replay"])
    with pytest.raises(AssertionError):
        _assert_common_contract(no_replay)
