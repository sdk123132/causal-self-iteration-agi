"""旁路第十三题：证据深度边界——afffirst 在弱证据下是否仍工作？

背景：主线装置只有 E3（3 点）与 E6（6 点）两档证据门，无 E1/E2。用户问的
「E1/E2 下 afffirst 的边界」按旁路口径构造：把 E3 的 3 个证据点确定性地截断为
前 2 点（E3sub2）/前 1 点（E3sub1）作为弱证据变体（旁路构造，非主线门），
E3 作锚点、E6 作强证据对照。

问题：证据点变少 → skeleton_status 的判定材料变少 → 过门/四关/亲和位次都变。
- 接管本身还成立吗（none16 < base）？
- afffirst 还救得回吗（afffirst16 > none16）？
- 注入 regime 的分界性质还在吗（aff16 ≈ none16，即平手 tie-break 无效）？

装置：D13 R2 注入 (2,1,0) 16 步 + 48 步规则养成，测量与养成同证据变体。
每变体 5 臂：base / none16 / aff16 / afffirst16 / rescue16（注入真骨架）。
4 变体 × 5 臂 = 20 格。

判据：
  V0 E3 锚点：base 133/800、none16 7/50 且 hash da1dae2f…、aff16 7/50、
     afffirst16 137/200、rescue 143/200 全部逐字复现（第十/十一题冻结值）。
  V1 各变体接管：none16 < base。
  V2 各变体 afffirst 救回：afffirst16 > none16。
  V3 regime 性质：aff16 <= afffirst16（平手 tie-break 在注入 regime 无效）。
  V4 不越上界：所有臂 <= rescue16。

用法：python evidence_depth_probe.py run --out <path>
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
LAM = d13.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
D13_R2_HASH = "da1dae2ff7ae5aa28a09307cb915a2a64b1f21b8a349cec0b3d2cc2884884fb0"
E3_ANCHORS = {"base": "133/800", "none16": "7/50", "aff16": "7/50",
              "afffirst16": "137/200", "rescue16": "143/200"}
VARIANTS = ("E3", "E6", "E3sub2", "E3sub1")
ARMS = ("base", "none16", "aff16", "afffirst16", "rescue16")


def task_with_evidence(task, variant):
    """构造截断证据的任务浅副本。E3sub2=E3 前2点，E3sub1=前1点；E3/E6 原样。"""
    if variant == "E3":
        return task
    if variant == "E6":
        return task
    if variant == "E3sub2":
        ev = task["evidence"]["E3"][:2]
    elif variant == "E3sub1":
        ev = task["evidence"]["E3"][:1]
    else:
        raise ValueError(variant)
    t2 = dict(task)
    t2["evidence"] = {variant: ev}
    return t2


def get_ev(state_graph, task, variant, seed):
    """按变体取证据（E3/E6 走原 interaction_evidence；截断变体走自造门名）。"""
    t = task_with_evidence(task, variant)
    ev, _ = ref.interaction_evidence(state_graph, t, variant, "adaptive", seed)
    return ev


def evidence_signals(points):
    sig = {}
    for S in r.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    return {S: i for i, S in enumerate(order)}


def rank_by_rule(pool, w, rule, rankmap):
    def key(raw):
        S = tuple(raw)
        if rule == "afffirst":
            return (rankmap[S], -w[ref._index(S)], S)
        if rule == "aff":
            return (-w[ref._index(S)], rankmap[S], S)
        if rule == "lex":
            return (-w[ref._index(S)], S)
        raise ValueError(rule)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d13.D13_K])


def run_arm(tasks, r2idx, s0, variant, rule, inj_skel, N):
    """N 步注入 + 64-N 步规则养成；rule='lex' 即 D13 原样（none 臂）。"""
    state = s0
    apply_log = []
    for step, idx in enumerate(r2idx[:64]):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        if step < N:
            chosen = d7.rank_candidates((inj_skel,), state[1], d13.D13_K)
        else:
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            if rule == "lex":
                chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            else:
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                rankmap = evidence_signals(points)
                chosen = rank_by_rule(pool, state[1], rule, rankmap)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
        apply_log.append(skel)
    return state, apply_log


def measure(state, tasks, variant):
    hits = []
    for idx in range(*d13.D13_HOLDOUT):
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


def w_readout(state):
    w = state[1]
    return {"w_210": int(w[ref._index(BAD)]), "w_430": int(w[ref._index(TRUTH)]),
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
    r2idx = list(d13.arm_indices()["R2"])

    cells = {}
    for variant in VARIANTS:
        for arm in ARMS:
            key = f"{variant}-{arm}"
            if arm == "base":
                m = {"level": measure(s0, tasks, variant)}
            else:
                if arm == "rescue16":
                    state, log = run_arm(tasks, r2idx, s0, variant, "lex", TRUTH, 16)
                elif arm == "none16":
                    state, log = run_arm(tasks, r2idx, s0, variant, "lex", BAD, 16)
                else:
                    rule = arm[:-2]  # aff16/afffirst16 -> aff/afffirst
                    state, log = run_arm(tasks, r2idx, s0, variant, rule, BAD, 16)
                cnt = Counter(S for S in log if S is not None)
                m = {"level": measure(state, tasks, variant),
                     "state_hash": ref.behavior_hash(state[0], state[1]),
                     "w_readout": w_readout(state),
                     "apply_n": sum(1 for S in log if S is not None),
                     "apply_inj": cnt[BAD if arm != "rescue16" else TRUTH],
                     "apply_true": cnt[TRUTH],
                     "apply_top": [[list(S), c] for S, c in cnt.most_common(6)]}
            cells[key] = m
            print(key, "level=", m["level"], flush=True)

    # 判据
    logic = {"V0_e3_anchors": all(cells[f"E3-{a}"]["level"] == E3_ANCHORS[a] for a in ARMS)
             and cells["E3-none16"].get("state_hash") == D13_R2_HASH}
    for v in VARIANTS:
        logic[f"V1_takeover_{v}"] = Fraction(cells[f"{v}-none16"]["level"]) < Fraction(cells[f"{v}-base"]["level"])
        logic[f"V2_afffirst_rescues_{v}"] = Fraction(cells[f"{v}-afffirst16"]["level"]) > Fraction(cells[f"{v}-none16"]["level"])
        logic[f"V3_aff_ineffective_{v}"] = Fraction(cells[f"{v}-aff16"]["level"]) <= Fraction(cells[f"{v}-afffirst16"]["level"])
        logic[f"V4_no_exceed_rescue_{v}"] = all(
            Fraction(cells[f"{v}-{a}"]["level"]) <= Fraction(cells[f"{v}-rescue16"]["level"])
            for a in ("none16", "aff16", "afffirst16"))
    result = {
        "schema": "sidequest-evidence-depth-v1",
        "note": "旁路：证据深度边界（E3sub2/E3sub1 为旁路构造，非主线门）；非主线判词。",
        "setup": {
            "s0_hash": d13.D13_HASH_S0, "inject_block": [r2idx[0], r2idx[-1] + 1],
            "inject_skel": list(BAD), "inject_len": 16,
            "holdout": list(d13.D13_HOLDOUT), "readout": "A|UNIFORM",
            "lambda": LAM, "K": d13.D13_K,
            "variants": list(VARIANTS),
            "variant_note": "E3=3点(主线门); E6=6点(主线门); E3sub2=E3前2点; E3sub1=E3前1点(旁路构造)",
            "arms": list(ARMS),
            "e3_anchors": E3_ANCHORS, "d13_r2_hash": D13_R2_HASH,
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
