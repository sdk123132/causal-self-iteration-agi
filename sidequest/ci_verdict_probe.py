"""第22题：按主线 D17 完整非劣判据（×3 族 bootstrap CI + 三道判别力门）重裁证据升级。

背景（修正第21题的表述缺口）：
  第21题报告把"点估计代价 0.0125/0.0225 < δ=1/20"解读为"按主线门槛通过非劣"，
  但主线 D17 的成文判据是：cost = mean_j(h_N0,j - h_N_aff,j) 的 ×3 族 bootstrap
  CI（seed 920403, tail 1/120, B=10000, bound=800）上界 < δ 且三道判别力门
  （underpowered / degenerate / near-degenerate）均未触发。afffirst 正是被
  CI 上界 0.0675 > δ 否决的，不是被点估计 0.04125 否决的。

本题在同一 s0 / Q1 块 / 800 留出上重跑第21题的三个 Q1 臂，落盘逐任务 hit，
按 d17 的逐字函数对象计算 CI 与判据，回答：
  证据升级（up16/up64）按主线 D17 的完整非劣门，到底过不过？

预注册判据（落盘前写死，不事后放宽）：
  C0 ANCHORS_OK        : 三臂 level / final_hash 逐字复现第21题冻结值
  C1 D17_CI_ANCHOR     : 用 D17 冻结 arm_hits 复现 cost=33/800 与 CI=[13/800,27/400]
  C2 UPGRADE_NONINFERIOR: up16 与 up64 均满足 CI 上界 < 1/20 且三道判别力门未触发
  C3 AFF_FAILS_SAME_GATE: afffirst 在同门下不通过（CI 上界 >= 1/20）
  C4 Q3_RESCUE_HOLDS   : 第21题冻结的 Q3_up16/up64 救回 D >= 9/20（引用冻结值，不重跑）

判词树：
  C0 或 C1 假 -> APPARATUS_FAIL（口径未对齐，余项不读）
  C2∧C3∧C4   -> EVIDENCE_UPGRADE_PASSES_MAINLINE_NONINFERIORITY
  C2 假且 C3∧C4 真 -> EVIDENCE_UPGRADE_NONINFERIORITY_UNPROVEN
  其余 -> MIXED_SIGNAL

注意：这是旁路读数，不回填 D 层、不判 RSI、不改主线任何文件。
"""

import argparse
import json
import sys
from fractions import Fraction

sys.path[:0] = [
    "src", "logs/automation", "sidequest",
]

import a_0916_d1_driver as ref
import a_0967_d7_driver as d7
import a_0996_d16_driver as d16
import a_1000_d17_driver as d17
import a_1003_d18_driver as d18
import evdepth2_probe as e2

Q1_BLOCK = (7616, 7680)
TASKS_N = d18.TASKS_N
LAM = d18.LAMBDA
K = d18.K

ARMS = {
    "Q1_none":  (Q1_BLOCK, "E3",    "lex"),
    "Q1_up16":  (Q1_BLOCK, "up16",  "lex"),
    "Q1_up64":  (Q1_BLOCK, "E6",    "lex"),
}
ARM_NAMES = tuple(ARMS)

# 第21题冻结锚由 sidequest/results/evidence_vs_aff_run1.json 在运行时读取，不手抄。
D17_COST_ANCHOR = "33/800"
D17_CI_ANCHOR = ["13/800", "27/400"]
Q21_Q3_RESCUE = {"Q3_up16": "12/25", "Q3_up64": "399/800"}  # 均 >= 9/20


def variant_at(schedule, step):
    if schedule == "up16":
        return "E3" if step < 16 else "E6"
    return schedule


def run_arm(tasks, s0, schedule, rule, block):
    """主线 D18 养成循环逐字同构；唯一变量 = 每步证据变体。seed 恒用 E3。"""
    state = d18.clone_state(s0)
    rows = []
    for step, idx in enumerate(range(*block)):
        task = tasks[idx]
        variant = variant_at(schedule, step)
        seed = ref.task_seed("PEAKED-A", "A", "E3", task["id"])
        ev = e2.get_ev(state[0], task, variant, seed)
        pool = tuple(d7.sample_skels_tilted(ref.PROPOSERS["PEAKED-A"], state[1], seed, LAM))
        if rule == "afffirst":
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            _, rankmap = d16.evidence_signals(points)
            chosen = d16.rank_skel_afffirst(pool, state[1], rankmap, K)
        else:
            chosen = d16.rank_candidates_lex(pool, state[1], K)
        trace, built = d18.call_loop(state[0], ev, chosen, "PEAKED-A", False,
                                     f"train:{schedule}:{rule}")
        passed = [i for i, rep in enumerate(trace.validations) if rep.passed]
        applied_graph = trace.applied_graph
        applied = applied_graph is not None
        if applied and (not passed or passed[0] >= len(built)):
            raise ref.ApparatusError("apply passed 索引异常")
        skel = tuple(built[passed[0]][0]) if applied else None
        state = d18.transition(state, applied_graph, skel)
        if state[2] != step + 1:
            raise ref.ApparatusError("交互步 t 未严格 +1")
        rows.append({"applied": applied,
                     "behavior_hash_after": ref.behavior_hash(state[0], state[1])})
    return {"state": state,
            "final_hash": ref.behavior_hash(state[0], state[1]),
            "applied_count": sum(1 for r in rows if r["applied"])}


def ci_record(h_a, h_b, label):
    """按 d17 逐字口径：cost=mean(a-b)，×3 CI + 三道判别力门。"""
    diffs = d17.cost_diffs(h_a, h_b)
    k = d17.k_disagreements(h_a, h_b)
    lo, hi = d17.bootstrap_ci(diffs, d17.CI_SEEDS["cost"], d17.TAIL_X3)
    width = hi - lo
    gates = d17.noninferiority_gates(width, k)
    passed = bool(hi < d17.DELTA and not gates["triggered"])
    return {
        "label": label,
        "cost": str(d17.mean_fraction(diffs)),
        "ci": [str(lo), str(hi)],
        "ci_width": str(width),
        "k": int(k),
        "gates": gates,
        "noninferior_pass": passed,
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    # 第21题真实锚点从冻结产物读取（不手抄）
    q21 = json.load(open("sidequest/results/evidence_vs_aff_run1.json", encoding="utf-8"))
    anchors = {k: (q21["cells"][k]["level"], q21["cells"][k]["final_hash"])
               for k in ARM_NAMES}

    tasks = d18.gen_tasks("A", TASKS_N, d18.TASK_SEEDS["A"])
    s0 = d18.load_s0()
    if ref.behavior_hash(s0[0], s0[1]) != q21["setup"]["s0_hash"]:
        raise ref.ApparatusError("s0 哈希与第21题冻结值不符")

    hits_map, cells = {}, {}
    for name, (block, schedule, rule) in ARMS.items():
        arm = run_arm(tasks, s0, schedule, rule, block)
        hits, viol = d18.measure(arm["state"], tasks, f"measure:{name}")
        hits_map[name] = [{"task": h["task"], "index": int(h["index"]),
                           "hit": int(h["hit"])} for h in hits]
        level = str(d17.mean_fraction([h["hit"] for h in hits]))
        cells[name] = {"level": level, "final_hash": arm["final_hash"],
                       "measure_violations": viol,
                       "applied_count": arm["applied_count"]}
        print(f"{name:10s} level={level:>9s} hash={arm['final_hash'][:12]} "
              f"viol={viol} applied={arm['applied_count']}", flush=True)

    # D17 冻结命中 → 验证 CI 实现逐字复现否决依据
    d17f = json.load(open("results/1000_d17_run1.json", encoding="utf-8"))
    aff = ci_record(d17f["arm_hits"]["N0"], d17f["arm_hits"]["N_aff"], "D17_aff_128step")

    up16 = ci_record(hits_map["Q1_none"], hits_map["Q1_up16"], "Q1_up16_vs_none")
    up64 = ci_record(hits_map["Q1_none"], hits_map["Q1_up64"], "Q1_up64_vs_none")

    anchors_ok = all(cells[k]["level"] == anchors[k][0] and
                     cells[k]["final_hash"] == anchors[k][1] for k in ARM_NAMES)
    d17_anchor_ok = (aff["cost"] == D17_COST_ANCHOR and aff["ci"] == D17_CI_ANCHOR)
    c2 = bool(up16["noninferior_pass"] and up64["noninferior_pass"])
    c3 = bool(not aff["noninferior_pass"])
    c4 = all(Fraction(v) >= Fraction(9, 20) for v in Q21_Q3_RESCUE.values())

    if not (anchors_ok and d17_anchor_ok):
        verdict = "APPARATUS_FAIL"
    elif c2 and c3 and c4:
        verdict = "EVIDENCE_UPGRADE_PASSES_MAINLINE_NONINFERIORITY"
    elif (not c2) and c3 and c4:
        verdict = "EVIDENCE_UPGRADE_NONINFERIORITY_UNPROVEN"
    else:
        verdict = "MIXED_SIGNAL"

    out = {
        "setup": {
            "q21_run1_sha": "8f889d4b",
            "q1_block": list(Q1_BLOCK), "holdout": list(d18.HOLDOUT),
            "ci_family": "x3", "ci_seed": d17.CI_SEEDS["cost"],
            "ci_tail": str(d17.TAIL_X3), "ci_b": d17.CI_B, "ci_bound": d17.CI_BOUND,
            "delta": str(d17.DELTA),
            "note": "seed 恒用 E3；唯一变量=证据点 3→6；逐任务 hit 落盘供独立重算",
        },
        "cells": cells,
        "ci": {"aff_anchor": aff, "up16": up16, "up64": up64},
        "hits": hits_map,
        "query_logic": {
            "C0_ANCHORS_OK": bool(anchors_ok),
            "C1_D17_CI_ANCHOR": bool(d17_anchor_ok),
            "C2_UPGRADE_NONINFERIOR": c2,
            "C3_AFF_FAILS_SAME_GATE": c3,
            "C4_Q3_RESCUE_HOLDS": c4,
        },
        "verdict": verdict,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, sort_keys=True, indent=1)

    print("\n=== CI 裁决（主线 D17 完整口径）===")
    for label, rec in (("aff", aff), ("up16", up16), ("up64", up64)):
        print(f"{label:6s} cost={rec['cost']:>9s} CI={rec['ci']} "
              f"k={rec['k']:>3d} gates={rec['gates']['labels']} "
              f"pass={rec['noninferior_pass']}")
    print("verdict =", verdict, flush=True)


if __name__ == "__main__":
    main()
