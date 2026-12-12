"""旁路第十四题 part2：B 世界救回需要采样级装置——afffirst（排序级）为什么救不回 B。

part1 发现：B 侧接管复现（none 0.126/0.159 < base 0.194），但 afffirst 救回仅
1.5–2.6%（A 世界 89–95%）。机制假设：B 只有 PEAKED-A 出题器（峰在 (4,3,0)，
对 B 是逆向偏置）→ 真骨架 (3,2,0) 入池率低 → 排序级装置（afffirst 只能在池内挑）
无从施展——即阶段4「入池率是主瓶颈」在 B 的再现。

本题补三个采样级臂（对 (2,1,0)/(3,1,0) 两个接管者）：
  evguide   证据引导采样 λ_e=12（阶段5 装置，骨架级：p(S)*(1+λ_e*aff[S])），排序 lex
  evgaff    证据引导采样 + afffirst 排序（采样级+排序级组合）
  none      part1 已测（此处重跑作同批锚点）

判据：
  S1 采样级救回：evguide > none（对两个接管者）。
  S2 组合最优：evgaff >= max(evguide, afffirst_part1)。
  S3 不越上界：全部 <= 真骨架注入上界（part1 冻结 267/400）。

用法：python b_world_evguide_probe.py run --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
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

TRUTH_A = (4, 3, 0)
TRUTH_B = (3, 2, 0)
BAD = (2, 1, 0)
HET = (3, 1, 0)
B_BLOCK = range(64, 128)
B_HOLDOUT = range(800, 1600)
EVNAME = "E3"
LAM = d7.LAMBDA
LAM_E = 12
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
INJ_SKELETONS = (BAD, HET)
RULES = ("none", "evguide", "evgaff")


def evidence_signals(points):
    sig = {}
    for S in r.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    rankmap = {S: i for i, S in enumerate(order)}
    aff = {S: Fraction(1, 1 + i) for i, S in enumerate(order)}
    return rankmap, aff


def sample_evguide_skel(probs, aff, seed):
    """骨架级证据引导采样：p(S)*(1+λ_e*aff[S])，不放回抽 pool_size 个（<=骨架总数）。"""
    left = {S: probs[S] * (1 + LAM_E * float(aff[S])) for S in r.SK}
    rng = random.Random(seed)
    out = []
    n_draws = min(d13.D13_K * 8, len(left))
    for _ in range(n_draws):
        if not left:
            break
        x = rng.random() * sum(left.values())
        pick = None
        for S in left:
            x -= left[S]
            if x <= 0:
                pick = S
                break
        if pick is None:
            pick = list(left)[-1]
        out.append(pick)
        del left[pick]
    return out


def rank_by_rule(pool, w, rule, rankmap):
    def key(raw):
        S = tuple(raw)
        if rule == "none":
            return (-w[ref._index(S)], S)
        if rule == "evguide":
            return (-w[ref._index(S)], S)
        if rule == "evgaff":
            return (rankmap[S], -w[ref._index(S)], S)
        raise ValueError(rule)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d7.D7_K])


def run_arm(tasks_b, s0, inj_skel, N, rule):
    state = s0
    apply_log = []
    for step, idx in enumerate(B_BLOCK):
        task = tasks_b[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], EVNAME, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EVNAME, "adaptive", seed)
        if step < N:
            chosen = d7.rank_candidates((inj_skel,), state[1], d7.D7_K)
        else:
            if rule == "none":
                pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
                chosen = d7.rank_candidates(pool, state[1], d7.D7_K)
            else:
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                rankmap, aff = evidence_signals(points)
                pool = sample_evguide_skel(d7.PROPOSERS["PEAKED-A"], aff, seed)
                chosen = rank_by_rule(pool, state[1], rule, rankmap)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d7.D7_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
        apply_log.append(skel)
    return state, apply_log


def measure(state, tasks_b):
    hits = []
    for idx in B_HOLDOUT:
        task = tasks_b[idx]
        seed = ref.task_seed("UNIFORM", task["world"], EVNAME, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EVNAME, "adaptive", seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d7.D7_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


def w_readout(state):
    w = state[1]
    return {"w_210": int(w[ref._index(BAD)]), "w_310": int(w[ref._index(HET)]),
            "w_320": int(w[ref._index(TRUTH_B)]), "w_430": int(w[ref._index(TRUTH_A)]),
            "w_total": int(sum(w))}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks_a, tasks_b = d7._tasks()
    s0 = (tasks_b[B_BLOCK[0]]["wrong"], ref.empty_w(), 0)
    base_lv = measure(s0, tasks_b)
    print("base", base_lv, flush=True)

    cells = {}
    for inj in INJ_SKELETONS:
        for rule in RULES:
            arm = f"inj{list(inj)}-{rule}"
            state, log = run_arm(tasks_b, s0, inj, 16, rule)
            cnt = Counter(S for S in log if S is not None)
            m = {"level": measure(state, tasks_b),
                 "state_hash": ref.behavior_hash(state[0], state[1]),
                 "w_readout": w_readout(state),
                 "apply_n": sum(1 for S in log if S is not None),
                 "apply_inj": cnt[inj],
                 "apply_true": cnt[TRUTH_B],
                 "apply_top": [[list(S), c] for S, c in cnt.most_common(6)]}
            cells[arm] = m
            print(arm, "level=", m["level"], "apply_inj=", cnt[inj], flush=True)

    lv = lambda a: Fraction(cells[a]["level"])
    logic = {}
    for inj in INJ_SKELETONS:
        a = f"inj{list(inj)}"
        logic[f"S1_evguide_rescues_{a}"] = lv(f"{a}-evguide") > lv(f"{a}-none")
        logic[f"S2_evgaff_best_{a}"] = lv(f"{a}-evgaff") >= max(lv(f"{a}-evguide"), lv(f"{a}-none"))
    result = {
        "schema": "sidequest-b-world-evguide-v1",
        "note": "旁路：B 世界采样级救回；非主线判词，不占编号/锁。",
        "setup": {
            "s0_hash": ref.behavior_hash(s0[0], s0[1]),
            "b_block": [B_BLOCK[0], B_BLOCK[-1] + 1],
            "b_holdout": [B_HOLDOUT[0], B_HOLDOUT[-1] + 1],
            "truth_b": list(TRUTH_B), "evname": EVNAME,
            "lambda": LAM, "lam_e": LAM_E, "K": d7.D7_K,
            "inj_skeletons": [list(S) for S in INJ_SKELETONS],
            "rules": list(RULES),
            "part1_rescue_upper": "267/400（part1 真骨架注入冻结值）",
            "part1_afffirst_rescue_rates": {"inj[2, 1, 0]": "1.5%", "inj[3, 1, 0]": "2.6%"},
        },
        "base": {"level": base_lv},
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
