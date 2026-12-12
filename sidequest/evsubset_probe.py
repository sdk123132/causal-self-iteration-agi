"""旁路第十七题：F9' 任意性检验——E6 全部 15 个 4 点子集注入普查（含 E3 最小升级路径）。

背景（Q15 遗留）：
- F9'：相界 = 骨架自由度 + 1 = 4 点。铁证是 E6sub4≡E6sub5≡E6 注入臂 hash 逐字节相同。
  但 E6sub4 只测了「前 4 点」r∈{-3,-2,-1,0}。E6 六格点 r∈{-3,-2,-1,0,1,2} 共
  C(6,4)=15 个 4 点子集——「任意 4 点都唯一可识别→自纠」这个强形式从未测过。
- E3 = {-2,0,1} = E6 索引 {1,3,4}（非前缀子集）。E3+1 点的三个变体
  {0,1,3,4}/{1,2,3,4}/{1,3,4,5} 本身就是 15 子集成员——同一普查同时回答
  「E3 最小升级成本 = +1 点是否足够」。
- 若某 4 点子集不自纠 → F9' 须修正为「4 个不退化点」且主线证据升级路线要挑点；
  若 15 子集全部自纠且末态 hash 相同 → 「证据深度相界只看点数不看位置」成立，
  证据升级路线对点的选择完全鲁棒。

装置（17 格，装置与 Q15 Part A 逐字同构）：
  Part A：15 个 4 点子集 I0123..I2345（I+升序索引，I0123=前4点=E6sub4），
    各 1 臂 none16（注 (2,1,0) 16 步 + D13 原样 lex 48 步），留出 4864-5664。
  锚格：E3-none16（冻结 7/50 & da1dae2f…）+ E6-none16（冻结 579/800 & 4bb4596f…，
    与 Q13/Q15 交叉锚）。
  静态普查：25 个留出任务 × 18 变体 × 23 骨架 skeleton_status——
    真骨架 unique 率、真/坏骨架证据秩。

判据：
  G0a 锚：E3-none16 == 7/50 & hash da1dae2f…。
  G0b 锚：E6-none16 == 579/800 & hash 4bb4596f…（=Q15 E6sub4 交叉锚）。
  G1_strong（F9' 强形式）：全部 15 子集 level==579/800 且 hash 前缀 4bb4596f
    →「相界只看点数不看位置」。
  G1_weak（F9' 弱形式）：全部 15 子集 level > 1/4（E6sub4 冻结 base）→ 无接管。
  G2（E3 最小升级）：I0134/I1234/I1345（=E3+{-3}/+{-1}/+{2}）level > 133/800
    （E3 冻结 base）→ +1 点即自纠。
  G3 静态：18 变体真骨架 unique 率全 1、真骨架秩 0。

用法：python evsubset_probe.py run --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))
sys.path.insert(0, str(ROOT / "sidequest"))

import a_0916_d1_driver as ref  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402
import evdepth2_probe as e2  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)
E6_R = r.EVIDENCE["E6"]  # (-3, -2, -1, 0, 1, 2)
E3_IDX = (1, 3, 4)       # E3={-2,0,1} 在 E6 中的索引
SUBSETS = tuple(combinations(range(6), 4))  # 15 个 4 点子集（升序索引）
E3P_SUBSETS = tuple(s for s in SUBSETS if s[:3] == E3_IDX)  # E3+1 的三个
VARIANT_NAMES = tuple("I" + "".join(map(str, s)) for s in SUBSETS)

# 冻结锚点（Q15 evdepth2 run1/run2 逐字节一致 00de543e…；Q13 evidence_depth 74a122b7…）
ANCHOR_E3 = ("7/50", "da1dae2ff7ae")
ANCHOR_E6 = ("579/800", "4bb4596fc612")
E3_BASE_FROZEN = "133/800"
E6SUB4_BASE_FROZEN = "1/4"


# ---------- 证据变体（索引子集；替换 e2.task_with_evidence） ----------

def task_with_evidence_ix(task, variant):
    if variant in ("E3", "E6"):
        return task
    assert variant.startswith("I") and len(variant) == 5, variant
    idx = tuple(int(c) for c in variant[1:])
    assert idx in SUBSETS, variant
    ev6 = task["evidence"]["E6"]
    by_r = {e.observations["r"]: e for e in ev6}
    ev = tuple(by_r[E6_R[i]] for i in idx)
    t2 = dict(task)
    t2["evidence"] = {variant: ev}
    return t2


e2.task_with_evidence = task_with_evidence_ix  # 注入（run_arm_a/measure_a 经 e2.get_ev 调用）


# ---------- 静态普查 ----------

def static_census(tasks):
    sample_idx = list(range(*d13.D13_HOLDOUT))[::32]  # 25 个留出任务
    out = {}
    variants = ["E3", "E6"] + list(VARIANT_NAMES)
    for variant in variants:
        truth_unique = 0
        truth_rank0 = 0
        bad_rank_sum = 0
        truth_rank_sum = 0
        n = 0
        for idx in sample_idx:
            task = tasks[idx]
            t2 = task_with_evidence_ix(task, variant)
            points = [(e.observations["r"], e.expected["m"]) for e in t2["evidence"][variant]]
            rankmap = e2.evidence_signals(points)
            st_t, _ = r.skeleton_status(points, TRUTH)
            if st_t == "unique":
                truth_unique += 1
            if rankmap[TRUTH] == 0:
                truth_rank0 += 1
            truth_rank_sum += rankmap[TRUTH]
            bad_rank_sum += rankmap[BAD]
            n += 1
        out[variant] = {
            "n_tasks": n,
            "truth_unique_rate": f"{truth_unique}/{n}",
            "truth_rank0_rate": f"{truth_rank0}/{n}",
            "truth_rank_mean": Fraction(truth_rank_sum, n),
            "bad_rank_mean": Fraction(bad_rank_sum, n),
        }
    return out


# ---------- 主流程 ----------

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

    # 锚格：E3 / E6
    for variant, key, anchor in (("E3", "E3-none16(anchor)", ANCHOR_E3),
                                 ("E6", "E6-none16(anchor)", ANCHOR_E6)):
        st, log = e2.run_arm_a(tasks_a, r2idx, s0, variant, "lex", BAD, 16)
        m = e2.cell_from(st, log, e2.measure_a(st, tasks_a, variant), BAD, TRUTH)
        cells[key] = m
        print(key, "level=", m["level"], "hash=", m["state_hash"][:12], flush=True)

    # Part A：15 个 4 点子集 none16
    for name in VARIANT_NAMES:
        st, log = e2.run_arm_a(tasks_a, r2idx, s0, name, "lex", BAD, 16)
        m = e2.cell_from(st, log, e2.measure_a(st, tasks_a, name), BAD, TRUTH)
        cells[f"{name}-none16"] = m
        print(name, "level=", m["level"], "hash=", m["state_hash"][:12], flush=True)

    # 静态普查
    census = static_census(tasks_a)

    # 判据
    sub_cells = {n: cells[f"{n}-none16"] for n in VARIANT_NAMES}
    e3p_names = tuple("I" + "".join(map(str, s)) for s in E3P_SUBSETS)
    logic = {
        "G0a_e3_anchor": cells["E3-none16(anchor)"]["level"] == ANCHOR_E3[0]
                         and cells["E3-none16(anchor)"]["state_hash"].startswith(ANCHOR_E3[1]),
        "G0b_e6_anchor": cells["E6-none16(anchor)"]["level"] == ANCHOR_E6[0]
                         and cells["E6-none16(anchor)"]["state_hash"].startswith(ANCHOR_E6[1]),
        "G1_strong_position_free": all(c["level"] == ANCHOR_E6[0]
                                       and c["state_hash"].startswith(ANCHOR_E6[1])
                                       for c in sub_cells.values()),
        "G1_weak_no_takeover": all(Fraction(c["level"]) > Fraction(E6SUB4_BASE_FROZEN)
                                   for c in sub_cells.values()),
        "G2_e3_upgrade_plus1": all(Fraction(sub_cells[n]["level"]) > Fraction(E3_BASE_FROZEN)
                                   for n in e3p_names),
        "G3_static_truth_unique": all(v["truth_unique_rate"] == f"{v['n_tasks']}/{v['n_tasks']}"
                                      and v["truth_rank0_rate"] == f"{v['n_tasks']}/{v['n_tasks']}"
                                      for v in census.values()),
    }
    n_distinct_hash = len({c["state_hash"] for c in sub_cells.values()})

    result = {
        "schema": "sidequest-evsubset-v1",
        "note": "旁路：F9' 任意性检验（E6 全部 15 个 4 点子集）；4 点子集为旁路构造，非主线门；非主线判词。",
        "setup": {
            "s0_hash": d13.D13_HASH_S0, "inject_block": [r2idx[0], r2idx[-1] + 1],
            "inject_skel": list(BAD), "inject_len": 16,
            "holdout_a": list(d13.D13_HOLDOUT),
            "e6_r_points": list(E6_R), "e3_indices": list(E3_IDX),
            "subsets": ["".join(map(str, s)) for s in SUBSETS],
            "e3p_subsets": ["".join(map(str, s)) for s in E3P_SUBSETS],
            "proposer": "PEAKED-A", "readout": "UNIFORM",
            "frozen_anchors": {"E3_none16": ANCHOR_E3, "E6_none16": ANCHOR_E6,
                               "E3_base": E3_BASE_FROZEN, "E6sub4_base": E6SUB4_BASE_FROZEN},
        },
        "cells": cells,
        "static_census": {k: {**v, "truth_rank_mean": str(v["truth_rank_mean"]),
                              "bad_rank_mean": str(v["bad_rank_mean"])}
                          for k, v in census.items()},
        "n_distinct_hash_subsets": n_distinct_hash,
        "query_logic": logic,
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WRITTEN", args.out, "logic=", json.dumps(logic, ensure_ascii=False),
          "n_distinct_hash=", n_distinct_hash, flush=True)


if __name__ == "__main__":
    main()
