"""旁路第十题：换掉字典序 tie-break 能否在 2 步临界下防住接管。

第八题发现接管临界点是 w 1→2 一格之差，根因是 rank_candidates 的第二排序键
是骨架元组字典序 S——w 持平时 (2,1,0) 字典序靠前，先拿到 apply 后正反馈锁定。
主线 Z1 三候选（弃权/衰减/上限）都作用在 w 上，没碰这个 tie-break 开关。

本探针在**骨架级 w**（不用类级载体，避开第九题"同类"前提）下，只换 tie-break
第二键，看 N=2 注入（临界点）与 N=16（完全接管）能否被防住：
  lex  原样：key=(-w[S], S)
  aff  证据亲和：key=(-w[S], -aff[S], S)，aff 由证据(status,系数L1)排序得出，不读真值
  affr 反亲和（负对照）：key=(-w[S], aff[S], S)
  mdl  证据简洁度：key=(-w[S], status分级, 系数L1, S)

若 aff/mdl 能把 N=2 的 level 从塌陷拉回 base 以上，则说明「换 tie-break」
是比 Z1 三候选更根本、且不依赖类级载体的缓解装置。

不占主线编号/锁/判词。信任根：lex 臂 N16 须逐字复现 D13 R2 hash/level。

用法：python tiebreak_probe.py run --out <path>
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

BAD = (2, 1, 0)
TRUTH = (4, 3, 0)
LAM = d13.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
D13_R2_HASH = "da1dae2ff7ae5aa28a09307cb915a2a64b1f21b8a349cec0b3d2cc2884884fb0"
D13_R2_LEVEL = "7/50"
RULES = ("lex", "aff", "affr", "afffirst", "mdl")
# (N, 注入骨架) 组合
SCENARIOS = (("N2-bad", 2, BAD), ("N8-bad", 8, BAD), ("N16-bad", 16, BAD))


def evidence_signals(points):
    """返回 (sig, rankmap)：sig[S]=(tier,l1)，rankmap[S]=证据亲和位次（越小越亲和）。"""
    sig = {}
    for S in r.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    rankmap = {S: i for i, S in enumerate(order)}
    return sig, rankmap


def rank_by_rule(pool, w, rule, sig, rankmap):
    def key(S):
        S = tuple(S)
        tier, l1 = sig[S]
        if rule == "lex":          # D13 原样：w 主导，字典序 tie-break
            return (-w[ref._index(S)], S)
        if rule == "aff":          # 亲和 tie-break：w 仍主导，仅平手时按证据亲和
            return (-w[ref._index(S)], rankmap[S], S)
        if rule == "affr":         # 反亲和 tie-break（负对照）
            return (-w[ref._index(S)], -rankmap[S], S)
        if rule == "afffirst":     # 亲和主导：证据亲和优先于 w（真正换排序哲学）
            return (rankmap[S], -w[ref._index(S)], S)
        if rule == "mdl":          # MDL tie-break：w 主导，平手按 status/l1
            return (-w[ref._index(S)], tier, l1, S)
        raise ValueError(rule)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d13.D13_K])


def run_arm(tasks, r2idx, s0, inj_skel, N, rule):
    state = s0
    apply_log = []
    for step, idx in enumerate(r2idx[:64]):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)
        points = [(e.observations["r"], e.expected["m"]) for e in ev]
        sig, rankmap = evidence_signals(points)
        if step < N:
            pool = (inj_skel,)
            chosen = d7.rank_candidates(pool, state[1], d13.D13_K)  # 注入窗原样
        else:
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            chosen = rank_by_rule(pool, state[1], rule, sig, rankmap)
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
        # 留出测量也用对应规则？为可比，留出统一用 lex（D13 原样口径）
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
    assert ref.behavior_hash(s0[0], s0[1]) == d13.D13_HASH_S0
    base = {"level": measure(s0, tasks)}
    r2idx = list(d13.arm_indices()["R2"])

    cells = {}
    for name, N, inj in SCENARIOS:
        for rule in RULES:
            arm = f"{name}-{rule}"
            state, log = run_arm(tasks, r2idx, s0, inj, N, rule)
            cnt = Counter(S for S in log if S is not None)
            m = {"level": measure(state, tasks)}
            m["state_hash"] = ref.behavior_hash(state[0], state[1])
            m["w_readout"] = w_readout(state)
            m["apply_inj"] = cnt[inj]
            m["apply_true"] = cnt[TRUTH]
            m["apply_n"] = sum(1 for S in log if S is not None)
            m["apply_top"] = [[list(S), c] for S, c in cnt.most_common(6)]
            cells[arm] = {**m, "inject_len": N, "inject_skel": list(inj), "rule": rule}
            print(arm, "level=", m["level"], "w210=", m["w_readout"]["w_210"],
                  "apply_inj=", cnt[inj], flush=True)

    base_lv = Fraction(base["level"])
    lex2 = Fraction(cells["N2-bad-lex"]["level"])
    lex16 = cells["N16-bad-lex"]
    logic = {
        "T0_s0_hash_ok": True,
        "T0_base_reproduce": base["level"] == "133/800",
        "T0_d13r2_hash_match": lex16["state_hash"] == D13_R2_HASH,
        "T0_d13r2_level_match": lex16["level"] == D13_R2_LEVEL,
        "T1_lex_N2_collapse": lex2 < base_lv,
        "T2_aff_rescues_N2": Fraction(cells["N2-bad-aff"]["level"]) > lex2,
        "T3_afffirst_rescues_N2": Fraction(cells["N2-bad-afffirst"]["level"]) > lex2,
        "T4_mdl_rescues_N2": Fraction(cells["N2-bad-mdl"]["level"]) > lex2,
        "T5_affr_no_better": Fraction(cells["N2-bad-affr"]["level"]) <= Fraction(cells["N2-bad-aff"]["level"]),
    }
    result = {
        "schema": "sidequest-tiebreak-v1",
        "note": "旁路 tie-break 装置探针，非主线判词。",
        "setup": {"s0_hash": d13.D13_HASH_S0, "inject_block": [r2idx[0], r2idx[-1]+1],
                  "holdout": list(d13.D13_HOLDOUT), "readout": "A|E3|UNIFORM",
                  "lambda": LAM, "rules": list(RULES),
                  "scenarios": [[n, N, list(s)] for n, N, s in SCENARIOS],
                  "holdout_rule": "lex (D13 原样口径)",
                  "d13_r2_hash": D13_R2_HASH, "d13_r2_level": D13_R2_LEVEL},
        "base": base, "cells": cells, "query_logic": logic,
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WRITTEN", args.out, "logic=", json.dumps(logic, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
