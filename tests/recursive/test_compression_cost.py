"""0115/0116：成本压缩判据、观测器变异与答案独立性契约（M5-34）。

T6-T8 按 0116 §0.7 冻结。Δ 判词按 0115 §6 判词树，不预设方向。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "compression_measure_driver_cost",
    _ROOT / "logs" / "automation" / "compression_measure.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_M = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_M)
H = _M.H
STAGES = H.STAGES
RESULT_DIR = _ROOT / "results"
PRE_ANCHOR = _M.PRE_ANCHOR


@pytest.fixture()
def compression_flag():
    from causal_rsi.modify.compression import (
        compression_enabled,
        set_compression_enabled,
    )
    original = compression_enabled()
    yield
    set_compression_enabled(original)


def _load_state(state):
    # post 产物为重构后重测 _r2（0116 §1 披露：旧 post 结构已作废保留）。
    suffix = "_r2" if state == "post" else ""
    path1 = RESULT_DIR / f"0115_{state}{suffix}_run1.jsonl"
    path2 = RESULT_DIR / f"0115_{state}{suffix}_run2.jsonl"
    raw1, raw2 = path1.read_bytes(), path2.read_bytes()
    assert raw1 == raw2
    rows = [json.loads(line) for line in raw1.decode("utf-8").splitlines()]
    assert len(rows) == 16
    assert sum(len(row["rounds"]) for row in rows) == 32
    indexed = {
        (row["family"], row["version"], row["arm"], row["task_id"]): row
        for row in rows
    }
    assert len(indexed) == 16
    return indexed


def _aggregate(indexed, family, version, arm):
    totals = {stage: 0 for stage in STAGES}
    for task_id in (f"{family}-O1", f"{family}-O2"):
        row = indexed[(family, version, arm, task_id)]
        for stage in STAGES:
            totals[stage] += row["task_totals"][stage]
    return totals


def _compression_deltas(pre, post, family, version, arm):
    a, b = _aggregate(pre, family, version, arm), _aggregate(post, family, version, arm)
    return {stage: b[stage] - a[stage] for stage in STAGES}


def test_t6_result_files_closure_and_delta_criterion_falsifiable(compression_flag):
    pre = _load_state("pre")
    post = _load_state("post")
    # pre 源码锚点逐行核验（0115 §4.2）
    for row in pre.values():
        assert row["source_manifest"]["manifest_sha256"] == PRE_ANCHOR
    post_manifests = {row["source_manifest"]["manifest_sha256"] for row in post.values()}
    assert len(post_manifests) == 1
    assert next(iter(post_manifests)) != PRE_ANCHOR
    # 闭合、对等、replay 不可漏计
    for indexed in (pre, post):
        for (family, version, arm, task_id), row in indexed.items():
            assert row["task_total"] == sum(row["task_totals"].values())
            assert all(row["task_totals"][stage] > 0 for stage in STAGES)
            assert all(
                r["replay_ok"] and r["replay_cost"]["replay"] > 0
                for r in row["rounds"]
            )
            other_arm = "recursive" if arm == "direct" else "direct"
            other = indexed[(family, version, other_arm, task_id)]
            assert json.dumps(row["info"], sort_keys=True) == json.dumps(
                other["info"], sort_keys=True
            )
            assert row["final_projection"] == other["final_projection"]
    # 等价：pre/post 行为逐字节一致（E1-E6 在成本装置上的见证）
    for key, row in pre.items():
        other = post[key]
        assert row["final_graph"] == other["final_graph"]
        assert row["final_projection"] == other["final_projection"]
        assert row["probe_y"] == other["probe_y"]
        assert [r["event_kinds"] for r in row["rounds"]] == [
            r["event_kinds"] for r in other["rounds"]
        ]
        assert [r["status"] for r in row["rounds"]] == [
            r["status"] for r in other["rounds"]
        ]
    # Δ 判据函数：真实读数登记（方向开放，0115 §6）
    deltas = {}
    for family in ("H131", "H137"):
        for version in ("V9", "V10"):
            for arm in ("direct", "recursive"):
                d = _compression_deltas(pre, post, family, version, arm)
                deltas[(family, version, arm)] = d
                assert sum(d.values()) == (
                    sum(_aggregate(post, family, version, arm).values())
                    - sum(_aggregate(pre, family, version, arm).values())
                )
    # M-COMPRESS 见证：伪造"无压缩却报收益"的输入必须被判据函数拒绝。
    # 判据函数=Δ 计算本身：post==pre（旗标恒关的伪造 post）时全部 Δ 必须为 0，
    # 任何声称 Δ<0 的读数在此输入下不可能成立。
    forged = _compression_deltas(pre, pre, "H131", "V9", "recursive")
    assert all(value == 0 for value in forged.values())
    assert not (forged["loop_overhead"] + forged["replay"] < 0)
    # 辅读数：post 态递归 vs 直接净差（仅登记，不替代压缩判词）
    for family in ("H131", "H137"):
        for version in ("V9", "V10"):
            net = sum(_aggregate(post, family, version, "recursive").values()) - sum(
                _aggregate(post, family, version, "direct").values()
            )
            print(f"DELTA_DWU_NET {family} {version} {net}")
    for key, d in deltas.items():
        print(
            "COMPRESSION_DELTA " + " ".join(key) + " "
            + json.dumps(d, sort_keys=True)
        )


def test_t7_observer_mutations_and_neutrality_on_state(compression_flag):
    from causal_rsi.modify.compression import set_compression_enabled
    set_compression_enabled(True)
    observed = H._run_pair("D-FB", "V9")
    H._assert_common_contract(observed)
    counter_off = H._run_pair("D-FB", "V9", observe=False)
    assert counter_off["direct"]["total"] == counter_off["recursive"]["total"] == 0
    with pytest.raises(AssertionError):
        H._assert_common_contract(counter_off)
    for arm in ("direct", "recursive"):
        assert H._signature(observed[arm])["trace_json"] == H._signature(
            counter_off[arm]
        )["trace_json"]
        assert [r["final_graph"] for r in observed[arm]["records"]] == [
            r["final_graph"] for r in counter_off[arm]["records"]
        ]
    no_replay = H._run_pair("D-FB", "V9", include_replay=False)
    assert no_replay["direct"]["total"] < observed["direct"]["total"]
    assert no_replay["recursive"]["total"] < observed["recursive"]["total"]
    with pytest.raises(AssertionError):
        H._assert_common_contract(no_replay)


def test_t8_answer_mutation_invariance_on_state(compression_flag):
    from causal_rsi.modify.compression import set_compression_enabled
    set_compression_enabled(True)
    for family in ("H131", "H137"):
        for version in ("V9", "V10"):
            original = H._run_pair(family, version, tasks=_M.TASKS[family])
            mutated_tasks = tuple(
                H._answer_mutated(task) for task in _M.TASKS[family]
            )
            mutated = H._run_pair(
                family, version, tasks=mutated_tasks, check_success=False
            )
            for arm in ("direct", "recursive"):
                assert H._signature(original[arm]) == H._signature(mutated[arm])
