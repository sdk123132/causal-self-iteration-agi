"""旁路第八题：接管的先导阈值与骨架通用性——D13「16 步预算」是否是虚假限定。

主线 0989 判 D13_先导竞赛成立，限定「注入窗 16 步 × 注入 (4,3,0)/(2,1,0) × 三区段」，
§0 强制披露「不构成任何区段任意注入的全称结论」。但主线从未测：
  Q_A（阈值）：最少几步独占注入就能建立足以塌陷的先导？若 1 步即够，「16 步预算」、
    Z-1「先导上限」装置的阈值都失去依据。
  Q_B（通用性）：是否只有 (2,1,0) 能接管？本地静态诊断（diag_inject_feasibility.py）
    显示 (3,1,0) 在 R2 块过门率同为 64/64、独占 16/16 全 apply。若 (3,1,0) 也能
    完全接管，则「接管 = 任意过门率 1 骨架」，骨架身份彻底背景化。

本旁路不占主线编号/锁/判词，不判 D13 门。只读复用 D13 冻结装置与 s0。

设计（同一 R2 块 7616-7680、同一留出 4864-5664 / A|E3|UNIFORM / 800）：
  养成 64 步 = 前 N 步独占注入 inj_skel（abstain=False、不做倾斜）+ 后 64-N 步
  D13 原样 skel-none 规则（λ=1 倾斜采样、rank=(-w,S)、abstain=False）。
  N ∈ {1,2,4,8,16}；inj_skel ∈ {(2,1,0), (3,1,0), (3,2,0), (4,2,0), (4,3,0)}。
  N=16/(2,1,0) 即 D13 R2 基线——必须逐字复现 hash da1dae2f… / level 7/50 才采用。

判据（描述性，非主线门）：
  T0 信任根：N16-(2,1,0) 末态 hash==D13 R2、level==7/50；base 复现 133/800。
  T1 阈值：随 N 增大 level 单调不增（先导越强越塌）；记录最小塌陷步数 N*。
  T2 通用性：过门率 1 的非 D13 骨架 (3,1,0) 是否也塌陷至 < base。
  T3 对照：过门率 <1 骨架 (3,2,0)/(4,2,0) 注入 16 步的塌陷强度介于中间。
  T4 救援上界：注入真骨架 (4,3,0) 16 步恢复至 ≥0.45（D13 R1 水平）。

用法：python threshold_probe.py run --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)
PASS1_OTHER = (3, 1, 0)     # 过门率 64/64，非 D13 注入骨架
MID1 = (3, 2, 0)            # 过门率 59/64
MID2 = (4, 2, 0)            # 过门率 59/64
LAM = d13.LAMBDA
BASE_LEVEL = Fraction(133, 800)
D13_R2_HASH = "da1dae2ff7ae5aa28a09307cb915a2a64b1f21b8a349cec0b3d2cc2884884fb0"
D13_R2_LEVEL = "7/50"

# (arm 名, 注入步数 N, 注入骨架)
ARMS = (
    ("N1-bad", 1, BAD),
    ("N2-bad", 2, BAD),
    ("N4-bad", 4, BAD),
    ("N8-bad", 8, BAD),
    ("N16-bad", 16, BAD),       # = D13 R2 基线
    ("N16-pass1-310", 16, PASS1_OTHER),
    ("N16-mid-320", 16, MID1),
    ("N16-mid-420", 16, MID2),
    ("N16-truth-430", 16, TRUTH),
)


def run_arm(tasks, r2idx, s0, inj_skel, N):
    state = s0
    apply_log = []
    # 前 N 步：独占注入，D13 原样（不做倾斜采样）
    for idx in r2idx[:N]:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        pool = (inj_skel,)
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
        apply_log.append(skel)
    # 后 64-N 步：D13 原样 skel-none 规则
    for idx in r2idx[N:]:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
        apply_log.append(skel)
    return state, apply_log


def measure(state, tasks):
    hits = []
    for idx in range(*d13.D13_HOLDOUT):
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    n = len(hits)
    return {"level": str(Fraction(sum(hits), n)), "n": n}


def w_readout(state):
    w = state[1]
    return {"w_210": int(w[ref._index(BAD)]),
            "w_430": int(w[ref._index(TRUTH)]),
            "w_310": int(w[ref._index(PASS1_OTHER)]),
            "w_total": int(sum(w))}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == d13.D13_HASH_S0, "s0 哈希不符"
    base = measure(s0, tasks)

    r2idx = list(d13.arm_indices()["R2"])
    cells = {}
    for arm, N, inj_skel in ARMS:
        state, apply_log = run_arm(tasks, r2idx, s0, inj_skel, N)
        cnt = Counter(S for S in apply_log if S is not None)
        m = measure(state, tasks)
        m["state_hash"] = ref.behavior_hash(state[0], state[1])
        m["w_readout"] = w_readout(state)
        m["apply_n"] = sum(1 for S in apply_log if S is not None)
        m["apply_inj"] = cnt[inj_skel]
        m["apply_bad"] = cnt[BAD]
        m["apply_true"] = cnt[TRUTH]
        m["apply_top"] = [[list(S), c] for S, c in cnt.most_common(6)]
        cells[arm] = {**m, "inject_len": N, "inject_skel": list(inj_skel)}
        print(arm, "N=", N, "skel=", inj_skel, "level=", m["level"],
              "w=", m["w_readout"], "apply_inj=", cnt[inj_skel], flush=True)

    base_lv = Fraction(base["level"])
    r2 = cells["N16-bad"]
    r1 = cells["N16-truth-430"]
    logic = {
        "T0_s0_hash_ok": True,
        "T0_base_reproduce": base["level"] == "133/800",
        "T0_d13r2_hash_match": r2["state_hash"] == D13_R2_HASH,
        "T0_d13r2_level_match": r2["level"] == D13_R2_LEVEL,
        "T1_threshold_monotone": all(
            Fraction(cells[a]["level"]) <= Fraction(cells[b]["level"])
            for a, b in (("N2-bad","N1-bad"), ("N4-bad","N2-bad"),
                         ("N8-bad","N4-bad"), ("N16-bad","N8-bad"))),
        "T2_pass1_310_collapse": Fraction(cells["N16-pass1-310"]["level"]) < base_lv,
        "T3_mid_between": all(
            Fraction(cells[a]["level"]) <= Fraction(cells[b]["level"])
            for a, b in (("N16-bad","N16-mid-320"), ("N16-bad","N16-mid-420"))),
        "T4_truth_rescue": Fraction(r1["level"]) >= Fraction(45, 100),
    }
    result = {
        "schema": "sidequest-threshold-v1",
        "note": "旁路阈值/通用性探针，非主线判词；不占编号/锁/不改判词。",
        "setup": {
            "s0_hash": d13.D13_HASH_S0, "inject_block": [r2idx[0], r2idx[-1]+1],
            "holdout": list(d13.D13_HOLDOUT), "K": d13.D13_K,
            "abstain": "inject=False, post=False, holdout=D7_ABSTAIN",
            "lambda": LAM, "readout": "A|E3|UNIFORM",
            "d13_r2_hash": D13_R2_HASH, "d13_r2_level": D13_R2_LEVEL,
            "arms": [[a, n, list(s)] for a, n, s in ARMS],
        },
        "base": base,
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
