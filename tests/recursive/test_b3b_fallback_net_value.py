"""0111/0112：V9/V10 单输入回退的直接 M1 vs 递归完整成本。

生产机制零修改。复用 0085/0086 的 DWU 观测器；每任务独立 offset 初形。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from causal_rsi.ir import CausalIR, Lit, Node, Op, Var
from causal_rsi.ir.expr import expr_to_dict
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


_BASE_SPEC = importlib.util.spec_from_file_location(
    "b3b_net_value_base_observer", Path(__file__).with_name("test_b3b_net_value.py")
)
assert _BASE_SPEC is not None and _BASE_SPEC.loader is not None
_BASE = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_BASE)
STAGES = _BASE.STAGES
_measure = _BASE._measure
_add_costs = _BASE._add_costs

OLD = "counterexample_offset,affine_fit"
NEW = "affine_fit,counterexample_offset"
VERSIONS = ("V9", "V10")
HOLDOUT_FAMILIES = ("H113", "H127")
EXPECTED_BUDGET = {
    "max_total_ast_nodes": 11,
    "max_node_ast_nodes": 5,
    "max_total_ops": 3,
}
ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "results"


def _task(family, task_id, variable, slope, c_x):
    intercept = 3 - slope
    c_y = slope * c_x + intercept
    return {
        "family": family,
        "task_id": f"{family}-{task_id}",
        "variable": variable,
        "slope": slope,
        "intercept": intercept,
        "initial_body": Op("add", (Var(variable), Lit(2))),
        "target": Op("add", (Op("mul", (Var(variable), Lit(slope))), Lit(intercept))),
        "evidence": (
            Evidence(f"{family}-{task_id}-h1", "history", {variable: 1}, {"y": 3, "z": 6}),
            Evidence(
                f"{family}-{task_id}-c1", "counterexample", {variable: c_x},
                {"y": c_y, "z": 2 * c_y},
            ),
        ),
        "probes": {f"{family}-{task_id}-p1": {variable: 5}},
        "probe_y": 5 * slope + intercept,
    }


FAMILIES = {
    "D-FB": (_task("D-FB", "O1", "x", 20, 4),),
    "H113": (
        _task("H113", "O1", "x", 28, 8),
        _task("H113", "O2", "w", 29, 9),
    ),
    "H127": (
        _task("H127", "O1", "q", 30, 10),
        _task("H127", "O2", "u", 31, 11),
    ),
}


def _source_manifest():
    files = {}
    for path in sorted((ROOT / "src" / "causal_rsi").rglob("*.py")):
        files[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    canonical = json.dumps(files, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {"files": files, "manifest_sha256": hashlib.sha256(canonical).hexdigest()}


def _install(reference, order, version):
    return install_executable_propose_interface(
        reference,
        order=order,
        allow_multiplicative_target=True,
        multivariable_target_enabled=True,
        single_input_fallback_enabled=True,
        covered_counterexample_monotonic=version == "V10",
        affine_target_enabled=False,
    )


def _graph(task, order, version):
    variable = task["variable"]
    base = CausalIR([
        Node(variable, "variable", (), Lit(0), {}),
        Node("y", "variable", (variable,), task["initial_body"], {}),
        Node("z", "variable", ("y",), Op("mul", (Var("y"), Lit(2))), {}),
    ])
    return _install(base, order, version)


def _order_of(graph):
    return graph.node("propose").body.value


def _candidate_info(reference, evidence, version):
    """答案不在签名中；只从图和证据构造 OLD/NEW 共同信息包。"""
    gaps = detect(reference, evidence)
    result = {}
    for order in (OLD, NEW):
        graph = _install(CausalIR.from_json(reference.to_json()), order, version)
        candidates = list(propose(graph, gaps, evidence))
        candidates.append(CandidatePatch(
            "prefer_first_valid_affine_fit", "propose", Lit(NEW)
        ))
        result[order] = [candidate.to_dict() for candidate in candidates]
    return result


def _candidate_info_from_current(current, evidence, version):
    reference = variable_projection(current)
    return _candidate_info(reference, evidence, version)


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


def _zero_costs():
    return {stage: 0 for stage in STAGES}


def _run_arm(tasks, version, recursive, observe=True, include_replay=True, check_success=True):
    source_before = _source_manifest()
    totals = _zero_costs()
    records = []
    all_trace_json = []
    secondary_forward = []
    secondary_replay = []
    wall = 0.0
    for task in tasks:
        current = _graph(task, OLD, version)
        info, info_cost, info_wall = _measure(
            lambda: _candidate_info_from_current(current, task["evidence"], version),
            "propose",
            observe,
        )
        wall += info_wall
        _add_costs(totals, info_cost)
        task_totals = _zero_costs()
        _add_costs(task_totals, info_cost)
        info_json = json.dumps(info, sort_keys=True, ensure_ascii=False)
        task_rounds = []
        for _ in range(2):
            before = current
            before_json = before.to_json()
            before_y = expr_to_dict(before.node("y").body)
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
                candidate.to_dict() in info[_order_of(before)]
                for candidate in forward.candidates
            )
            replay_cost = _zero_costs()
            replay_predicts = 0
            replay_wall = 0.0
            replayed_json = None
            replay_ok = False
            if include_replay:
                reset_predict_counter()
                replayed, replay_cost, replay_wall = _measure(
                    lambda: _replay(forward, before, task, recursive),
                    "replay",
                    observe,
                )
                replay_predicts = predict_call_count()
                replayed_json = replayed.to_json()
                replay_ok = replayed_json == forward.to_json()
                assert replay_ok
            secondary_replay.append(replay_predicts)
            wall += replay_wall
            next_current, transfer_cost, transfer_wall = _measure(
                lambda: forward.final_graph,
                "forward",
                observe,
            )
            wall += transfer_wall
            for costs in (forward_cost, replay_cost, transfer_cost):
                _add_costs(totals, costs)
                _add_costs(task_totals, costs)
            apply_events = [event for event in forward.event_log.events if event.kind == "apply"]
            applied_target = (
                apply_events[-1].payload["candidate"]["target"] if apply_events else None
            )
            task_rounds.append({
                "task_id": task["task_id"],
                "status": forward.status,
                "event_kinds": [event.kind for event in forward.event_log.events],
                "applied_target": applied_target,
                "before_y": before_y,
                "after_y": expr_to_dict(forward.final_graph.node("y").body),
                "forward_cost": forward_cost,
                "replay_cost": replay_cost,
                "transfer_cost": transfer_cost,
                "replay_executed": include_replay,
                "replay_ok": replay_ok,
                "forward_predicts": forward_predicts,
                "replay_predicts": replay_predicts,
                "candidate_ids": [candidate.candidate_id for candidate in forward.candidates],
                "input_unchanged": before.to_json() == before_json,
            })
            all_trace_json.append({"forward": forward.to_json(), "replay": replayed_json})
            current = next_current
        probe_name = next(iter(task["probes"]))
        probe_y = predict(variable_projection(current), task["probes"][probe_name]).values["y"]
        if check_success:
            assert current.node("y").body == task["target"]
            assert probe_y == task["probe_y"]
        records.append({
            "task_id": task["task_id"],
            "info": info,
            "info_json": info_json,
            "info_cost": info_cost,
            "probe": task["probes"],
            "probe_y": probe_y,
            "rounds": task_rounds,
            "task_totals": task_totals,
            "task_total": sum(task_totals.values()),
            "final_projection": variable_projection(current).to_json(),
            "final_graph": current.to_json(),
        })
    source_after = _source_manifest()
    assert source_before == source_after
    return {
        "totals": totals,
        "total": sum(totals.values()),
        "records": records,
        "trace_json": all_trace_json,
        "secondary_forward": secondary_forward,
        "secondary_replay": secondary_replay,
        "wall": wall,
        "source_before": source_before,
        "source_after": source_after,
        "python_version": sys.version,
    }


def _run_pair(family_name, version, observe=True, include_replay=True, *, tasks=None, check_success=True):
    selected = FAMILIES[family_name] if tasks is None else tasks
    direct = _run_arm(selected, version, False, observe, include_replay, check_success)
    recursive = _run_arm(selected, version, True, observe, include_replay, check_success)
    assert [record["info_json"] for record in direct["records"]] == [
        record["info_json"] for record in recursive["records"]
    ]
    assert [record["final_projection"] for record in direct["records"]] == [
        record["final_projection"] for record in recursive["records"]
    ]
    return {"direct": direct, "recursive": recursive}


def _signature(arm):
    return {
        "totals": arm["totals"],
        "total": arm["total"],
        "records": arm["records"],
        "trace_json": arm["trace_json"],
        "secondary_forward": arm["secondary_forward"],
        "secondary_replay": arm["secondary_replay"],
        "source_before": arm["source_before"],
        "source_after": arm["source_after"],
        "python_version": arm["python_version"],
    }


def _summary(pair):
    direct, recursive = pair["direct"], pair["recursive"]
    return {
        "direct_totals": direct["totals"],
        "recursive_totals": recursive["totals"],
        "direct_total": direct["total"],
        "recursive_total": recursive["total"],
        "delta": recursive["total"] - direct["total"],
    }


def _assert_common_contract(pair):
    direct, recursive = pair["direct"], pair["recursive"]
    assert direct["source_before"] == direct["source_after"] == recursive["source_before"] == recursive["source_after"]
    for arm in (direct, recursive):
        assert arm["total"] == sum(arm["totals"].values())
        assert all(arm["totals"][stage] > 0 for stage in STAGES)
        assert len(arm["secondary_replay"]) == len(arm["secondary_forward"])
        for record in arm["records"]:
            assert record["task_total"] == sum(record["task_totals"].values())
            assert record["info_cost"]["propose"] > 0
            assert len(record["rounds"]) == 2
            for round_reading in record["rounds"]:
                assert round_reading["replay_executed"]
                assert round_reading["replay_ok"]
                assert round_reading["replay_cost"]["replay"] > 0
                assert round_reading["input_unchanged"]
    for record in direct["records"]:
        assert [round_reading["status"] for round_reading in record["rounds"]] == ["applied", "no_gap"]
        assert record["rounds"][0]["applied_target"] == "y"
        assert record["rounds"][1]["applied_target"] is None
        assert all("propose_rule" not in round_reading["event_kinds"] for round_reading in record["rounds"])
    for record in recursive["records"]:
        first, second = record["rounds"]
        assert [first["status"], second["status"]] == ["applied", "applied"]
        assert "propose_rule" in first["event_kinds"]
        assert first["applied_target"] == "propose"
        assert first["before_y"] == first["after_y"]
        assert second["applied_target"] == "y"
        assert "propose_rule" not in second["event_kinds"]


def _run_all():
    return {
        (family, version): _run_pair(family, version)
        for family in HOLDOUT_FAMILIES
        for version in VERSIONS
    }


def _result_rows(all_pairs):
    rows = []
    for family in HOLDOUT_FAMILIES:
        for version in VERSIONS:
            pair = all_pairs[(family, version)]
            for arm_name in ("direct", "recursive"):
                arm = pair[arm_name]
                for record in arm["records"]:
                    rows.append({
                        "family": family,
                        "version": version,
                        "arm": arm_name,
                        "task_id": record["task_id"],
                        "info": record["info"],
                        "info_cost": record["info_cost"],
                        "probe": record["probe"],
                        "probe_y": record["probe_y"],
                        "rounds": record["rounds"],
                        "task_totals": record["task_totals"],
                        "task_total": record["task_total"],
                        "final_projection": record["final_projection"],
                        "final_graph": record["final_graph"],
                        "source_manifest": arm["source_after"],
                        "python_version": arm["python_version"],
                    })
    return rows


def _canonical_jsonl(rows):
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


def _answer_mutated(task):
    changed = dict(task)
    changed["target"] = Op("add", (
        task["target"], Op("mul", (Var("answer_only_mutation"), Lit(0)))
    ))
    return changed


def test_f1_interface_fair_info_and_source_snapshot():
    for version in VERSIONS:
        pair = _run_pair("D-FB", version)
        _assert_common_contract(pair)
        graph = _graph(FAMILIES["D-FB"][0], OLD, version)
        meta = graph.node("propose").meta
        assert meta["version"] == (9 if version == "V9" else 10)
        assert meta["single_input_fallback_enabled"] is True
        assert meta["multivariable_target_enabled"] is True
        assert ("covered_counterexample_monotonic" in meta) is (version == "V10")
        assert pair["direct"]["source_after"]["manifest_sha256"] == pair["recursive"]["source_after"]["manifest_sha256"]


def test_f2_h113_common_success_paths_and_determinism():
    for version in VERSIONS:
        pair = _run_pair("H113", version)
        _assert_common_contract(pair)
        repeated = _run_pair("H113", version)
        assert _signature(pair["direct"]) == _signature(repeated["direct"])
        assert _signature(pair["recursive"]) == _signature(repeated["recursive"])
        print("B3B_FALLBACK_SUMMARY H113", version, json.dumps(_summary(pair), sort_keys=True))


def test_f3_h127_common_success_paths_and_determinism():
    for version in VERSIONS:
        pair = _run_pair("H127", version)
        _assert_common_contract(pair)
        repeated = _run_pair("H127", version)
        assert _signature(pair["direct"]) == _signature(repeated["direct"])
        assert _signature(pair["recursive"]) == _signature(repeated["recursive"])
        print("B3B_FALLBACK_SUMMARY H127", version, json.dumps(_summary(pair), sort_keys=True))


def test_f4_cost_observer_replay_mutations_and_semantic_neutrality():
    observed = _run_pair("D-FB", "V9")
    _assert_common_contract(observed)
    counter_off = _run_pair("D-FB", "V9", observe=False)
    assert counter_off["direct"]["total"] == counter_off["recursive"]["total"] == 0
    with pytest.raises(AssertionError):
        _assert_common_contract(counter_off)
    for arm_name in ("direct", "recursive"):
        assert _signature(observed[arm_name])["trace_json"] == _signature(counter_off[arm_name])["trace_json"]
        assert [r["final_graph"] for r in observed[arm_name]["records"]] == [
            r["final_graph"] for r in counter_off[arm_name]["records"]
        ]
    no_replay = _run_pair("D-FB", "V9", include_replay=False)
    assert no_replay["direct"]["total"] < observed["direct"]["total"]
    assert no_replay["recursive"]["total"] < observed["recursive"]["total"]
    assert not any(r["replay_ok"] for arm in no_replay.values() for record in arm["records"] for r in record["rounds"])
    with pytest.raises(AssertionError):
        _assert_common_contract(no_replay)


def test_f5_answer_mutation_cannot_change_probe_trace_or_cost():
    for family in ("D-FB", "H113", "H127"):
        for version in VERSIONS:
            original = _run_pair(family, version)
            mutated_tasks = tuple(_answer_mutated(task) for task in FAMILIES[family])
            mutated = _run_pair(
                family, version, tasks=mutated_tasks, check_success=False
            )
            for arm_name in ("direct", "recursive"):
                assert _signature(original[arm_name]) == _signature(mutated[arm_name])


def test_f6_result_files_cost_closure_and_readonly_determinism():
    path1 = RESULT_DIR / "0112_b3b_fallback_net_value_run1.jsonl"
    path2 = RESULT_DIR / "0112_b3b_fallback_net_value_run2.jsonl"
    raw1, raw2 = path1.read_bytes(), path2.read_bytes()
    assert raw1 == raw2
    rows = [json.loads(line) for line in raw1.decode("utf-8").splitlines()]
    assert len(rows) == 16
    assert sum(len(row["rounds"]) for row in rows) == 32
    indexed = {(row["family"], row["version"], row["arm"], row["task_id"]): row for row in rows}
    assert len(indexed) == 16
    for (family, version, arm, task_id), row in indexed.items():
        assert row["task_total"] == sum(row["task_totals"].values())
        assert all(row["task_totals"][stage] > 0 for stage in STAGES)
        assert all(r["replay_ok"] and r["replay_cost"]["replay"] > 0 for r in row["rounds"])
        other_arm = "recursive" if arm == "direct" else "direct"
        other = indexed[(family, version, other_arm, task_id)]
        assert json.dumps(row["info"], sort_keys=True) == json.dumps(other["info"], sort_keys=True)
        assert row["final_projection"] == other["final_projection"]
        assert row["source_manifest"] == other["source_manifest"]
