"""第23题：D20 判据树下的 afffirst 前缀 vs 证据升级前缀 正面对撞。

背景：
  D20（docs/1009，2026-12-10）判 `D20_前缀16_救回且低代价`：Q3_p16 D=421/800
  （恢复 r 真）、cost=3/400 且 ×2 CI 上界 19/800 < δ（非劣 p 真），
  并把"前 16 步 afffirst → 后 48 步 lex"称为 afffirst 线的唯一可部署候选。
  主线随后 D 层封笔。
  第21/22题已证"证据升级 E3→E6"在 D17 的 ×3 族判据下正式过非劣，
  但那是"前 E3 后 E6"的升级日程——与 D20 的"前干预后回基线"方向相反。

本题：
  在 D20 自己的装置/判据树内（同 s0、同 Q1/Q3 块、同 800 留出、同 ×2 族
  tail=1/80 seed 920601/920602 端点 (125,9875)、同三道判别力门），
  把两種前缀日程正面对撞：
    p16-aff = 前 16 步 afffirst 排序 → 后 48 步 lex  （D20 冻结臂，锚点）
    p16-ev  = 前 16 步 E6 证据     → 后 48 步 E3    （新臂；排序全程 lex）
  唯一变量 = 前 16 步的干预层（排序层 vs 证据层）；seed 恒用 E3 排除混杂。

  机制问题（D20 预注册 §2 自己提出、从未测过）：证据升级放在前缀后，
  后 48 步回到 E3，会不会被原先导重新锁回塌陷？

六臂（Q1/Q3 × none/p16-aff/p16-ev）：
  Q1_none / Q3_none 锚 D20（level 569/800 & 9/50，hash 3d5ae647…/154573ac…）
  Q1_p16-aff / Q3_p16-aff 锚 D20（D=43/80 & 421/800、cost=3/400、
     ci[-7/800,19/800]、hash 5c9855a9…/f370b9af…、engagement 11/8）
  Q1_p16-ev / Q3_p16-ev 新臂

预注册判据：
  C0 ANCHORS_OK          : 四锚臂 level/hash/D 逐字复现 D20；两 p16-aff 参与 11/8
  C1 CI_CALIBER_ANCHOR   : 用 D20 冻结 arm_hits 复现 D(Q3_p16)=421/800、CI、
                           cost=3/400、CI [-7/800,19/800]、dcount=32
  C2 EV_RECOVERS         : D(Q3_p16-ev) >= 9/20 且 ×2 CI 不含 0
  C3 EV_NONINFERIOR      : cost_ev CI 上界 < 1/20 且三判别力门未触发
  C4 EV_ENGAGES          : 前 16 步证据变体实际改变证据点数 3->6（结构性真）

判词：
  C0 或 C1 假 -> HEAD2HEAD_APPARATUS_FAIL
  C2∧C3∧C4   -> PREFIX16_EVIDENCE_EQUIVALENT
  (C2 假)∧(C3真) -> PREFIX16_EVIDENCE_RECOVERY_FAIL
  (C2真)∧(C3假) -> PREFIX16_EVIDENCE_COST_FAIL
  其余 -> PREFIX16_EVIDENCE_BOTH_FAIL

旁路证据，不回填 D 层、不改主线任何文件、不判 RSI。
"""

import argparse
import json
import sys
from fractions import Fraction

sys.path[:0] = ["src", "logs/automation", "sidequest"]

import a_0916_d1_driver as ref
import a_0967_d7_driver as d7
import a_0996_d16_driver as d16
import a_1003_d18_driver as d18
import a_1000_d17_driver as d17
import a_1008_d20_driver as d20
import evdepth2_probe as e2

COST_GATES = d17.noninferiority_gates  # D20 §2 逐字沿用 D17 三道判别力门

Q1 = d20.BLOCKS["Q1"]
Q3 = d20.BLOCKS["Q3"]
TASKS_N = d20.TASKS_N
LAM = d20.LAMBDA
K = d20.K
PREFIX = d20.PREFIX

# 臂名 -> (块, 日程, 排序规则)
ARMS = {
    "Q1_none":    (Q1, "none",   "lex"),
    "Q1_p16aff":  (Q1, "p16aff", "prefix"),
    "Q1_p16ev":   (Q1, "p16ev",  "lex"),
    "Q3_none":    (Q3, "none",   "lex"),
    "Q3_p16aff":  (Q3, "p16aff", "prefix"),
    "Q3_p16ev":   (Q3, "p16ev",  "lex"),
}

# D20 冻结锚（level/D/engagement 取自 docs/1009；hash 运行时从冻结产物读，避免手抄）
ANCHOR = {
    "Q1_none":    {"level": "569/800", "hash_key": "Q1_none"},
    "Q3_none":    {"level": "9/50",    "hash_key": "Q3_none"},
    "Q1_p16aff":  {"level": "563/800", "hash_key": "Q1_p16", "D": "43/80", "engagement": 11},
    "Q3_p16aff":  {"level": "277/400", "hash_key": "Q3_p16", "D": "421/800", "engagement": 8},
}


def ev_variant(schedule, step):
    if schedule == "p16ev":
        return "E6" if step < PREFIX else "E3"
    return "E3"


def run_arm(tasks, s0, name):
    block, schedule, rule = ARMS[name]
    state = d20.clone_state(s0)
    ev_points_first16 = []
    aff_diff = 0
    for step, idx in enumerate(range(*block)):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", "A", "E3", task["id"])
        variant = ev_variant(schedule, step)
        ev = e2.get_ev(state[0], task, variant, seed)
        if step < PREFIX and schedule == "p16ev":
            ev_points_first16.append(len(ev))
        pool = tuple(d7.sample_skels_tilted(ref.PROPOSERS["PEAKED-A"], state[1], seed, LAM))
        lex_ref = d16.rank_candidates_lex(pool, state[1], K)
        if rule == "prefix" and step < PREFIX:
            chosen = d16.rank_skel_afffirst(
                pool, state[1], d16.evidence_signals(
                    [(e.observations["r"], e.expected["m"]) for e in ev])[1], K)
            if d20.engagement_step(chosen, lex_ref):
                aff_diff += 1
        else:
            chosen = lex_ref
        trace, built = d20.call_loop(state[0], ev, chosen, "PEAKED-A", False, f"train:{name}")
        passed = [i for i, rep in enumerate(trace.validations) if rep.passed]
        graph = trace.applied_graph
        applied = graph is not None
        skel = tuple(built[passed[0]][0]) if applied and passed and passed[0] < len(built) else None
        state = d20.transition(state, graph, skel)
        if state[2] != step + 1:
            raise ref.ApparatusError(f"{name}/{step} 交互步不连续")
    hits, viol = d20.measure(state, tasks, f"measure:{name}")
    return {
        "final_hash": ref.behavior_hash(state[0], state[1]),
        "level": str(d20.mean_fraction([h["hit"] for h in hits])),
        "aff_diff": aff_diff,
        "ev_points_first16": ev_points_first16,
        "hits": [{"task": h["task"], "index": int(h["index"]), "hit": int(h["hit"])} for h in hits],
        "measure_violations": viol,
    }


def ci_record(h_arm, h_base, seed, label):
    diffs = d20.paired_diffs(h_arm, h_base)
    lo, hi = d20.bootstrap_ci(diffs, seed, d20.TAIL_X2)
    ci = [lo, hi]
    d = d20.mean_fraction(diffs)
    return {"label": label, "D": str(d), "ci": [str(lo), str(hi)],
            "excludes_zero": bool(d20.excludes_zero(ci))}


def cost_record(h_none, h_arm, label):
    diffs = d20.paired_diffs(h_none, h_arm)
    lo, hi = d20.bootstrap_ci(diffs, d20.CI_SEEDS["cost"], d20.TAIL_X2)
    width = hi - lo
    dcount = sum(1 for a, b in zip(h_none, h_arm) if a["hit"] != b["hit"])
    gates = COST_GATES(width, dcount)
    return {"label": label, "cost": str(d20.mean_fraction(diffs)),
            "ci": [str(lo), str(hi)], "ci_width": str(width), "dcount": dcount,
            "gates": gates, "noninferior": bool(hi < d20.DELTA and not gates["triggered"])}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = d20.gen_tasks("A", TASKS_N, d20.TASK_SEEDS["A"])
    s0 = d20.load_s0()
    if ref.behavior_hash(s0[0], s0[1]) != d20.S0_HASH:
        raise ref.ApparatusError("s0 锚不符")

    cells = {}
    for name in ARMS:
        cell = run_arm(tasks, s0, name)
        cells[name] = cell
        print(f"{name:12s} level={cell['level']:>9s} hash={cell['final_hash'][:12]} "
              f"affdiff={cell['aff_diff']} evpts={cell['ev_points_first16'][:3]} "
              f"viol={cell['measure_violations']}", flush=True)

    # D20 冻结 base（D20 §2：D_X = level_X − level_base，不是减 none）
    d20f = json.load(open("results/1008_d20_run1.json", encoding="utf-8"))
    base_hits = d20f["arm_hits"]["base"]
    base_level = d20f["conditions"]["Q1_none"]["level_base"]

    # 锚点校验（level/hash/参与数；D 用 level − base 复算）
    anchor_ok = True
    for name, spec in ANCHOR.items():
        c = cells[name]
        frozen_hash = d20f["hashes"][spec["hash_key"]]
        anchor_ok &= (c["level"] == spec["level"] and c["final_hash"] == frozen_hash)
        if "D" in spec:
            d = Fraction(c["level"]) - Fraction(base_level)
            anchor_ok &= (str(d) == spec["D"])
        if "engagement" in spec:
            anchor_ok &= (c["aff_diff"] == spec["engagement"])
    print("anchors_ok =", anchor_ok, flush=True)

    # D20 冻结 CI 锚
    science = d20f["science"]
    d_ci = ci_record(d20f["arm_hits"]["Q3_p16"], d20f["arm_hits"]["base"],
                     d20.CI_SEEDS["D_Q3_p16"], "D20_Q3_p16_anchor")
    c_ci = cost_record(d20f["arm_hits"]["Q1_none"], d20f["arm_hits"]["Q1_p16"],
                       "D20_cost_anchor")
    ci_anchor_ok = (d_ci["D"] == science["D_Q3_p16"]["point"] and
                    d_ci["ci"] == science["D_Q3_p16"]["ci"] and
                    c_ci["cost"] == science["cost"]["point"] and
                    c_ci["ci"] == science["cost"]["ci"] and
                    c_ci["dcount"] == science["cost"]["dcount"])
    print("ci_anchor_ok =", ci_anchor_ok, d_ci, c_ci, flush=True)

    # 新臂读数（×2 口径；恢复用 base 配对，与 D20 §2 逐字同）
    ev_rec = ci_record(cells["Q3_p16ev"]["hits"], base_hits,
                       d20.CI_SEEDS["D_Q3_p16"], "Q3_p16ev")
    ev_cost = cost_record(cells["Q1_none"]["hits"], cells["Q1_p16ev"]["hits"],
                          "Q1_p16ev_cost")
    aff_rec = ci_record(cells["Q3_p16aff"]["hits"], base_hits,
                        d20.CI_SEEDS["D_Q3_p16"], "Q3_p16aff_recomputed")
    aff_cost = cost_record(cells["Q1_none"]["hits"], cells["Q1_p16aff"]["hits"],
                           "Q1_p16aff_cost_recomputed")
    c2 = bool(Fraction(ev_rec["D"]) >= d20.RECOVER_THRESHOLD and ev_rec["excludes_zero"])
    c3 = bool(ev_cost["noninferior"])
    c4 = all(n == 6 for n in cells["Q3_p16ev"]["ev_points_first16"])
    if not (anchor_ok and ci_anchor_ok):
        verdict = "HEAD2HEAD_APPARATUS_FAIL"
    elif c2 and c3 and c4:
        verdict = "PREFIX16_EVIDENCE_EQUIVALENT"
    elif (not c2) and c3:
        verdict = "PREFIX16_EVIDENCE_RECOVERY_FAIL"
    elif c2 and (not c3):
        verdict = "PREFIX16_EVIDENCE_COST_FAIL"
    else:
        verdict = "PREFIX16_EVIDENCE_BOTH_FAIL"

    out = {
        "setup": {
            "d20_run1_sha": "see results/1008_d20_run1.json",
            "blocks": {"Q1": list(Q1), "Q3": list(Q3)},
            "prefix": PREFIX, "ci_tail": str(d20.TAIL_X2),
            "ci_endpoints": d20.CI_ENDPOINTS["x2"],
            "seeds": d20.CI_SEEDS, "delta": str(d20.DELTA),
            "note": "seed 恒用 E3；唯一变量=前16步干预层（aff 排序 vs E6 证据）；排序全程 lex 用于 ev 臂",
        },
        "cells": {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in cells.items()},
        "hits": {k: v["hits"] for k, v in cells.items()},
        "ci": {"aff_rec": aff_rec, "aff_cost": aff_cost, "ev_rec": ev_rec,
               "ev_cost": ev_cost, "d20_anchors": {"rec": d_ci, "cost": c_ci}},
        "query_logic": {
            "C0_ANCHORS_OK": bool(anchor_ok), "C1_CI_CALIBER_ANCHOR": bool(ci_anchor_ok),
            "C2_EV_RECOVERS": c2, "C3_EV_NONINFERIOR": c3, "C4_EV_ENGAGES": c4,
        },
        "verdict": verdict,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, sort_keys=True, indent=1)

    print("\n=== D20 判据树下对撞 ===")
    for label, rec in (("aff", aff_rec), ("ev", ev_rec)):
        print(f"{label:5s} rec D={rec['D']:>9s} CI={rec['ci']} excludes0={rec['excludes_zero']}")
    for label, rec in (("aff", aff_cost), ("ev", ev_cost)):
        print(f"{label:5s} cost={rec['cost']:>9s} CI={rec['ci']} dcount={rec['dcount']} "
              f"gates={rec['gates']['labels']} pass={rec['noninferior']}")
    print("verdict =", verdict, flush=True)


if __name__ == "__main__":
    main()
