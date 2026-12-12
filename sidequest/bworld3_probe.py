"""旁路第十六题：PEAKED-B 闭合实验——装置缺口（F10）能否由一个出题器定义闭合？

背景（Q14 遗留）：B 世界塌陷可复现（inj-none 101/800 < base 31/160），但排序级
（afffirst 救回 1.5–2.6%）与采样级（evguide/evgaff 仍低于 base）装置都救不回；
真骨架注入上界 267/400 正常 → 瓶颈锁定在池构成：唯一峰值出题器 PEAKED-A
把 0.9 概率压在 A 真骨架 (4,3,0) 上，B 真骨架 (3,2,0) 只有 1/220——逆向偏置。

本题构造 PEAKED-B（与 PEAKED-A 逐字同构，峰换 (3,2,0)），若它 alone 或配合
afffirst 能救回 B，则 F10「装置级缺口」从推测变为可闭合实证，主线的最小修改
路径就是加一个出题器定义。

装置（B 世界，6 格）：养成块 range(64,128)、注入 (2,1,0) 16 步、留出 range(800,1600)，
与 b_world_probe 逐字同构；仅出题器/规则按臂切换。
  pkB-none            无注入，PEAKED-B 养成，lex——B 自有出题器下的健康基线
  pkB-inj-none        注入后 lex + PEAKED-B——好出题器 alone 是否防塌
  pkB-inj-afffirst    注入后 afffirst + PEAKED-B——完整闭合候选
  pkB-rescue          注入 (3,2,0) 后 lex + PEAKED-B——上界
  pkA-inj-none(anchor)      PEAKED-A 复跑，须逐字复现 Q14 冻结 101/800 & hash 1375c4fe…
  pkA-inj-afffirst(anchor)  同上，须逐字复现 107/800 & hash 9a857a2a…

判据：
  V0 双锚逐字复现（装置同一性）。
  V1 B 健康：pkB-none >= base(PEAKED-A) 31/160。
  V2 出题器 alone 防塌：pkB-inj-none >= 31/160。
  V3 闭合：pkB-inj-afffirst > 107/800（pkA 下 afffirst 水平）。
  V4 不越上界：pkB 各注入臂 <= pkB-rescue。

用法：python bworld3_probe.py run --out <path>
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
import a_0872_driver as r  # noqa: E402

BAD = (2, 1, 0)
TRUTH_B = (3, 2, 0)
LAM = d7.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
B_BLOCK = range(64, 128)
B_HOLDOUT = range(800, 1600)
EVNAME = "E3"

# Q14 part1 冻结锚点（b_world_s100_run1/run2 逐字节一致 f8f96a3c…）
PKA_NONE_ANCHOR = ("101/800", "1375c4fe2939")
PKA_AFFFIRST_ANCHOR = ("107/800", "9a857a2a277e")
PKA_BASE = "31/160"

# PEAKED-B：与 PEAKED-A 逐字同构（0.9 峰 + 其余均摊），峰换 B 真骨架
def make_peaked_b():
    sks = [S for S in r.SK]
    rest = [S for S in sks if S != TRUTH_B]
    p_peak = Fraction(9, 10)
    p_rest = (Fraction(1) - p_peak) / len(rest)
    return {S: (p_peak if S == TRUTH_B else p_rest) for S in sks}


PROPOSER_B = make_peaked_b()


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
        if rule == "lex":
            return (-w[ref._index(S)], S)
        raise ValueError(rule)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d7.D7_K])


def run_arm(tasks_b, s0, proposer, rule, inj_skel, N):
    state = s0
    apply_log = []
    for step, idx in enumerate(B_BLOCK):
        task = tasks_b[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], EVNAME, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EVNAME, "adaptive", seed)
        if step < N:
            chosen = d7.rank_candidates((inj_skel,), state[1], d7.D7_K)
        else:
            pool = d7.sample_skels_tilted(proposer, state[1], seed, LAM)
            if rule == "lex":
                chosen = d7.rank_candidates(pool, state[1], d7.D7_K)
            else:
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                rankmap = evidence_signals(points)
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
    return {"w_210": int(w[ref._index(BAD)]), "w_320": int(w[ref._index(TRUTH_B)]),
            "w_430": int(w[ref._index((4, 3, 0))]), "w_total": int(sum(w))}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    _, tasks_b = d7._tasks()
    s0 = (tasks_b[B_BLOCK[0]]["wrong"], ref.empty_w(), 0)

    cells = {}
    plan = [
        ("pkB-none", PROPOSER_B, "lex", None, 0),
        ("pkB-inj-none", PROPOSER_B, "lex", BAD, 16),
        ("pkB-inj-afffirst", PROPOSER_B, "afffirst", BAD, 16),
        ("pkB-rescue", PROPOSER_B, "lex", TRUTH_B, 16),
        ("pkA-inj-none(anchor)", d7.PROPOSERS["PEAKED-A"], "lex", BAD, 16),
        ("pkA-inj-afffirst(anchor)", d7.PROPOSERS["PEAKED-A"], "afffirst", BAD, 16),
    ]
    for key, prop, rule, inj, N in plan:
        st, log = run_arm(tasks_b, s0, prop, rule, inj, N)
        cnt = Counter(S for S in log if S is not None)
        cells[key] = {"level": measure(st, tasks_b),
                      "state_hash": ref.behavior_hash(st[0], st[1]),
                      "w_readout": w_readout(st), "apply_n": sum(cnt.values()),
                      "apply_inj": cnt[inj] if inj else 0,
                      "apply_true": cnt[TRUTH_B],
                      "apply_top": [[list(S), c] for S, c in cnt.most_common(6)]}
        print(key, "level=", cells[key]["level"], flush=True)

    logic = {
        "V0_anchor_none": cells["pkA-inj-none(anchor)"]["level"] == PKA_NONE_ANCHOR[0]
                          and cells["pkA-inj-none(anchor)"]["state_hash"].startswith(PKA_NONE_ANCHOR[1]),
        "V0_anchor_afffirst": cells["pkA-inj-afffirst(anchor)"]["level"] == PKA_AFFFIRST_ANCHOR[0]
                              and cells["pkA-inj-afffirst(anchor)"]["state_hash"].startswith(PKA_AFFFIRST_ANCHOR[1]),
        "V1_pkB_healthy": Fraction(cells["pkB-none"]["level"]) >= Fraction(PKA_BASE),
        "V2_proposer_alone_prevents": Fraction(cells["pkB-inj-none"]["level"]) >= Fraction(PKA_BASE),
        "V3_closure": Fraction(cells["pkB-inj-afffirst"]["level"]) > Fraction(PKA_AFFFIRST_ANCHOR[0]),
        "V4_no_exceed_rescue": all(Fraction(cells[a]["level"]) <= Fraction(cells["pkB-rescue"]["level"])
                                   for a in ("pkB-none", "pkB-inj-none", "pkB-inj-afffirst")),
    }
    result = {
        "schema": "sidequest-bworld3-v1",
        "note": "旁路：PEAKED-B 闭合实验（PEAKED-B 为旁路构造，非主线出题器）；非主线判词。",
        "setup": {
            "s0": "tasks_b[64].wrong + empty_w（与 b_world_probe 逐字同构）",
            "block": [B_BLOCK[0], B_BLOCK[-1] + 1], "holdout": [B_HOLDOUT[0], B_HOLDOUT[-1]],
            "inject_skel": list(BAD), "inject_len": 16, "rescue_skel": list(TRUTH_B),
            "proposer_a_peak": 0.9, "proposer_b_peak": float(PROPOSER_B[TRUTH_B]),
            "proposer_b_rest": float(PROPOSER_B[(4, 3, 0)]),
            "pka_base_frozen": PKA_BASE, "pka_anchors": {
                "none": list(PKA_NONE_ANCHOR), "afffirst": list(PKA_AFFFIRST_ANCHOR)},
            "lambda": LAM, "K": d7.D7_K, "abstain": d7.D7_ABSTAIN, "readout": "UNIFORM",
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
