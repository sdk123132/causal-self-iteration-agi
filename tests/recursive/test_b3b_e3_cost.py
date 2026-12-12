"""M5-73 契约：B3b-E3 完整动态成本测量的装置可失败性（docs/0150 §2.3 C1–C4、§3 F1–F5、判词树 §4）。

先红后绿：本文件先于驱动落盘，驱动不存在时 M03 收集期即失败（记录实现前红读数）；
驱动落盘并行为正确后全部转绿。本文件只断言装置性质，不预设 ΔDWU 的方向或数值。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

DRIVER = ROOT / "logs" / "automation" / "m73_b3b_e3_cost.py"
RES = ROOT / "results"
OUT_179_1 = RES / "0150_b3b_e3_cost_179_run1.json"
OUT_179_2 = RES / "0150_b3b_e3_cost_179_run2.json"
OUT_181_1 = RES / "0150_b3b_e3_cost_181_run1.json"
OUT_181_2 = RES / "0150_b3b_e3_cost_181_run2.json"
STAGES = ("propose", "predict", "validate", "apply", "loop_overhead", "replay")


def _load_driver():
    if not DRIVER.exists():
        pytest.fail(f"驱动不存在（实现前红）：{DRIVER}")
    spec = importlib.util.spec_from_file_location("m73_driver", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- C1：非恒真 ----------

def test_c1_positive_path_cost_nonzero():
    """C1：正向路径 forward 与 replay 的 DWU 必须严格为正（不得恒零/恒真）。"""
    d = _load_driver()
    rows = d.calib_rows(limit=1)
    assert rows, "校准行不得为空"
    for row in rows:
        assert row["cost"]["total"] > 0
        assert row["cost"]["replay"] > 0
        assert row["cost"]["propose"] > 0
        assert row["cost"]["predict"] > 0
        assert row["cost"]["validate"] > 0
        assert row["cost"]["apply"] > 0
        assert row["cost"]["loop_overhead"] > 0
        assert sum(row["cost"][s] for s in STAGES) == row["cost"]["total"]


# ---------- C1 负向：M-A 关观测必须使计数归零并让断言实际变红 ----------

def test_c1_mutation_observer_off_zero_and_contract_red():
    d = _load_driver()
    on = d.calib_rows(limit=1)
    off = d.calib_rows(limit=1, observe=False)
    assert all(r["cost"]["total"] == 0 for r in off)
    assert all(r["cost"]["total"] > 0 for r in on)
    with pytest.raises(AssertionError):
        d.assert_cost_contract(off)


# ---------- C2：replay 不可漏计 ----------

def test_c2_replay_counted_and_omission_red():
    d = _load_driver()
    rows = d.calib_rows(limit=1)
    for row in rows:
        assert row["replay_executed"] is True
        assert row["cost"]["replay"] > 0
    no_replay = d.calib_rows(limit=1, include_replay=False)
    assert any(r["replay_executed"] is False for r in no_replay)
    assert all(r["cost"]["replay"] == 0 for r in no_replay)
    assert sum(r["cost"]["total"] for r in no_replay) < sum(r["cost"]["total"] for r in rows)
    with pytest.raises(AssertionError):
        d.assert_cost_contract(no_replay)


# ---------- C3：确定性 ----------

def test_c3_determinism_rows_and_costs():
    d = _load_driver()
    a = d.calib_rows(limit=1)
    b = d.calib_rows(limit=1)
    assert d.semantic_signature(a) == d.semantic_signature(b)
    assert [r["cost"] for r in a] == [r["cost"] for r in b], "逐阶段 DWU 必须确定"


# ---------- C4：观测不改变语义 ----------

def test_c4_observation_neutrality():
    d = _load_driver()
    on = d.calib_rows(limit=1)
    off = d.calib_rows(limit=1, observe=False)
    assert d.strip_cost(on) == d.strip_cost(off)


# ---------- M-C：机制臂携带 c2 的证据见证 ----------

def test_mc_mechanism_arm_carries_c2():
    d = _load_driver()
    rows = d.heldout_rows(179, mut="MC")
    mech = [r for r in rows if r["system"] == "V11" and r["tolerance"] is True]
    direct = [r for r in rows if r["system"] == "V11" and r["tolerance"] is False]
    assert mech and direct, "机制臂与直接臂行均不得为空"
    assert all(r["evidence_set"] == "E2" for r in mech)
    assert all(r["gap_ids"] != ["c1", "c2"] or r["status"] == "no_valid_candidate" for r in mech)
    assert all(r["evidence_set"] == "E2" for r in direct)


def test_mc_delta_equals_switch_only_red():
    """M-C 判红见证：机制臂被裁为 E₂ 后，ΔDWU 必须等于纯开关分解 Δ。"""
    d = _load_driver()
    rows = d.heldout_rows(179, mut="MC")
    g1 = [r for r in rows if r["system"] == "V11" and r["evidence_set"] == "E3"]
    assert g1 == [], "M-C 下机制臂不得携带 E₃"
    s = d.summarize_family(rows)
    assert s["delta_mechanism"] == s["delta_switch"]


# ---------- 单元行结构契约 ----------

def test_row_schema():
    d = _load_driver()
    rows = d.heldout_rows(179)
    assert len(rows) == 45, f"每族 9 任务 × 5 格 = 45 行，实际 {len(rows)}"
    need = {"seed", "role", "task_id", "layer", "system", "evidence_set", "tolerance",
            "status", "gap_ids", "candidates", "theta_sem", "poly_final", "replay_equal",
            "cost", "cell"}
    for r in rows:
        assert need <= set(r), f"缺字段 {need - set(r)}"
        assert set(r["cost"]) == set(STAGES) | {"total"}


# ---------- F3/F5 成功终态与开关等价（留出族）----------

def test_f3_both_arms_common_success_179():
    d = _load_driver()
    rows = d.heldout_rows(179)
    s = d.summarize_family(rows)
    assert s["mech_ok"] == 9, f"机制臂共同成功终态须 9/9，实际 {s['mech_ok']}"
    assert s["direct_ok"] == 9, f"直接臂共同成功终态须 9/9，实际 {s['direct_ok']}"


def test_f3_both_arms_common_success_181():
    d = _load_driver()
    rows = d.heldout_rows(181)
    s = d.summarize_family(rows)
    assert s["mech_ok"] == 9
    assert s["direct_ok"] == 9


def test_f5_switch_state_field_equivalence():
    d = _load_driver()
    rows = d.heldout_rows(179)
    bad = d.switch_equivalence_mismatch(rows)
    assert bad == [], f"E₂ ON/OFF 字段须逐项相等，差异 {bad[:3]}"


def test_f2_candidate_equivalence_across_evidence():
    d = _load_driver()
    rows = d.heldout_rows(179)
    bad = d.candidate_mismatch(rows)
    assert bad == [], f"G1/G2/G3 候选须逐字节相同，差异 {bad[:3]}"


# ---------- 复验门 R：与已登记读数逐字段一致 ----------

def test_gate_r_heldout_179_matches_registered():
    d = _load_driver()
    bad = d.gate_r_mismatch(179)
    assert bad == [], f"179 留出格须与 0144 已登记读数逐字段一致，差异 {bad[:3]}"


def test_gate_r_heldout_181_matches_registered():
    d = _load_driver()
    bad = d.gate_r_mismatch(181)
    assert bad == [], f"181 留出格须与 0146 已登记读数逐字段一致，差异 {bad[:3]}"


# ---------- 产物：双跑字节一致 ----------

@pytest.mark.parametrize("family,pa,pb", [
    (179, OUT_179_1, OUT_179_2),
    (181, OUT_181_1, OUT_181_2),
])
def test_heldout_artifacts_double_run_byte_identical(family, pa, pb):
    if not (pa.exists() and pb.exists()):
        pytest.skip(f"正式相产物尚未生成：family {family}")
    assert pa.read_bytes() == pb.read_bytes(), "双跑必须逐字节一致"
    d = json.loads(pa.read_text(encoding="utf-8"))
    assert d["family_seed"] == family
    assert d["verdict"], "产物须含判词"
    assert len(d["rows"]) == 45


# ---------- 首测值登记断言（0085 §5.5 同款）----------

def test_registered_first_measurement_values():
    if not OUT_179_1.exists():
        pytest.skip("正式相尚未运行")
    d = json.loads(OUT_179_1.read_text(encoding="utf-8"))
    assert d["delta_mechanism"] == d["sum_mech"] - d["sum_direct"]
    assert d["sum_mech"] == sum(r["cost"]["total"] for r in d["rows"]
                               if r["cell"] == "G1")
    assert d["sum_direct"] == sum(r["cost"]["total"] for r in d["rows"]
                                  if r["cell"] == "G2")