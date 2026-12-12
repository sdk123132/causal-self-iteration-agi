"""旁路第十八题：证据升级时机曲线——E3 先跑 K 步再切 E6，塌陷还救得回来吗。

背景（Q17 遗留候选）：
- Q17 证明 4 点证据任意子集消灭接管（F9''：冒名骨架可满足性崩溃），但全部是
  「全程 4 点」的静态升级。主线若走证据升级路线，真正可操作的参数是**时机**：
  系统已在 E3（3 点）下被注入/塌陷推进了 K 步，此时切 E6 还来得及吗？
- 第八题已知 N=2 临界、step 4 正反馈锁定（E3 下）。若 K=4/8/16/32 才升级，
  E6 的「冒名可满足性崩溃」能否拆掉已建立的 w 正反馈？

装置（与 Q15/Q17 Part A 逐字同构，7 格）：
  D13 R2 注入装置原样（s0 hash 断言、前 16 步独占注 (2,1,0)、后 48 步 PEAKED-A+lex、
  留出 4864–5664 UNIFORM）。变体调度：step < K 用 E3，step >= K 用 E6。
  K ∈ {0, 2, 4, 8, 16, 32}，外加 K=64（全程 E3）锚格。
  每个 K 读双口径：E6 读数（升级后 regime 的留出水平）+ E3 读数（塌陷口径）。

判据：
  H0 锚：K=0 全程 E6 ≡ Q13 冻结 579/800 & 4bb4596f…（E6 读数）。
  H0b 锚：K=64 全程 E3 ≡ D13 R2 冻结 7/50 & da1dae2f…（E3 读数）。
  H1 升级时效曲线：报告 level(E6读数) 与 level(E3读数) 随 K 的完整曲线，
    定位「最晚可救 K*」——最后一个 level(E6) > base 201/800 的 K。
  H2 单调性：rescue 效果随 K 非增（允许平台期）。
  H3 机制读数：末态 w210/w430/apply_bad 随 K 的变化（升级是否拆掉正反馈）。

用法：python evupgrade_probe.py run --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))
sys.path.insert(0, str(ROOT / "sidequest"))

import a_0916_d1_driver as ref  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import evdepth2_probe as e2  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)
LAM = d13.LAMBDA
D13_K = d13.D13_K

# 冻结锚点
ANCHOR_E6 = ("579/800", "4bb4596fc612")   # Q13 E6 none16（E6 读数）
ANCHOR_E3 = ("7/50", "da1dae2ff7ae")      # D13 R2（E3 读数）
E6_BASE = "201/800"                        # Q13 E6 base（升级后 regime 的塌陷参考线）

KS = (0, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64)


def run_arm_schedule(tasks, r2idx, s0, k_switch):
    """变体调度养成：step < k_switch 用 E3，step >= k_switch 用 E6；注入 16 步原样。"""
    state = s0
    apply_log = []
    for step, idx in enumerate(r2idx[:64]):
        task = tasks[idx]
        variant = "E3" if step < k_switch else "E6"
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev = e2.get_ev(state[0], task, variant, seed)
        if step < 16:
            chosen = d7.rank_candidates((BAD,), state[1], D13_K)
        else:
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            chosen = d7.rank_candidates(pool, state[1], D13_K)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
        apply_log.append(skel)
    return state, apply_log


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks_a = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == d13.D13_HASH_S0, "s0 哈希不符"
    r2idx = list(d13.arm_indices()["R2"])

    cells = {}
    for k in KS:
        st, log = run_arm_schedule(tasks_a, r2idx, s0, k)
        m = e2.cell_from(st, log, e2.measure_a(st, tasks_a, "E6"), BAD, TRUTH)
        m["level_e3_readout"] = e2.measure_a(st, tasks_a, "E3")
        cells[f"K{k}"] = m
        print(f"K{k}", "level_E6=", m["level"], "level_E3=", m["level_e3_readout"],
              "hash=", m["state_hash"][:12],
              "w210=", m["w_readout"]["w_210"], "inj=", m["apply_inj"], flush=True)

    logic = {
        "H0_anchor_k0": cells["K0"]["level"] == ANCHOR_E6[0]
                        and cells["K0"]["state_hash"].startswith(ANCHOR_E6[1]),
        "H0b_anchor_k64": cells["K64"]["level_e3_readout"] == ANCHOR_E3[0]
                          and cells["K64"]["state_hash"].startswith(ANCHOR_E3[1]),
        "H1_last_rescuable_K": None,  # 曲线读数，落盘后人工定位
        "H2_rescue_plateau": all(Fraction(cells[f"K{k}"]["level"]) > Fraction(E6_BASE)
                                 for k in (2, 4, 8, 16, 24, 32, 40, 48, 56)),
        "H2_informative_monotone": all(
            Fraction(cells[f"K{a}"]["level"]) >= Fraction(cells[f"K{b}"]["level"])
            for a, b in zip(KS, KS[1:])),
        "H3_feedback_broken_by_upgrade": all(
            cells[f"K{k}"]["w_readout"]["w_210"] < cells["K64"]["w_readout"]["w_210"]
            for k in (2, 4, 8, 16, 32)),
    }

    result = {
        "schema": "sidequest-evupgrade-v1",
        "note": "旁路：证据升级时机曲线；变体调度为旁路构造，非主线门；非主线判词。",
        "setup": {
            "s0_hash": d13.D13_HASH_S0, "inject_block": [r2idx[0], r2idx[-1] + 1],
            "inject_skel": list(BAD), "inject_len": 16,
            "holdout_a": list(d13.D13_HOLDOUT),
            "schedule": "step<K 用 E3，step>=K 用 E6；读数 E6 + E3 双口径",
            "ks": list(KS), "proposer": "PEAKED-A", "readout": "UNIFORM",
            "frozen_anchors": {"E6_none16": ANCHOR_E6, "E3_none16": ANCHOR_E3,
                               "E6_base": E6_BASE},
        },
        "cells": cells,
        "query_logic": logic,
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WRITTEN", args.out, "logic=", json.dumps(logic, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
