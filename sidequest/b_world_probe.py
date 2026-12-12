"""旁路第十四题：B 世界复现——接管机制与 afffirst 解药是否世界一般？

第十一/十二题在 A 世界证明 afffirst 通吃三种接管模式。但整个证据链都在 A 世界
（真骨架 (4,3,0)）。B 世界（真骨架 (3,2,0)，tasks_b 1600 条，留出 800–1600）：
1. 骨架「可门性」是否改变？——B 侧 23 骨架 × 16 步注入普查（apply 计数）。
2. 注入接管在 B 是否成立？——注入 (2,1,0)/(3,1,0) 后留出 B 是否塌陷。
3. afffirst 在 B 是否救回？——且 B 只有 PEAKED-A 出题器可用，其峰在 (4,3,0)，
   对 B 是**逆向采样偏置**（跨世界归零难题的方向）——若 afffirst 仍救回，
   解药对不利采样偏置也稳健。

装置：B 养成块 range(64,128)（64 步，与留出 800–1600 不相交），s0B=(tasks_b[64]["wrong"], 0)，
出题器 PEAKED-A / λ=1 / K=3 / abstain=False，留出 B 800 用 UNIFORM+lex 口径。
臂：对每个注入骨架 S ∈ {(2,1,0),(3,1,0),(3,2,0)}：
  none（D13 原样 lex）/ aff（平手 tie-break）/ afffirst / rescue（S=B 真骨架注入）
另加 23 骨架注入普查诊断段。

判据：
  W1 B 侧接管：none 臂 level < base（对 (2,1,0)/(3,1,0)）。
  W2 afffirst 跨世界救回：afffirst > none 对每个接管成立的注入骨架。
  W3 regime 性质保持：aff <= afffirst（注入 regime 平手 tie-break 无效）。
  W4 逆向偏置下不劣：afffirst 在 B 的救回幅度与 A 世界同量级（描述性对比）。

用法：python b_world_probe.py run --out <path>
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

TRUTH_A = (4, 3, 0)
TRUTH_B = (3, 2, 0)
BAD = (2, 1, 0)
HET = (3, 1, 0)
B_BLOCK = range(64, 128)          # B 养成块，64 步
B_HOLDOUT = range(800, 1600)      # D7_B_HOLDOUT
EVNAME = "E3"
LAM = d7.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
INJ_SKELETONS = (BAD, HET, TRUTH_B)
RULES = ("none", "aff", "afffirst")   # none=D13 原样 lex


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
        if rule == "none":          # D13 原样：w 主导 + 字典序
            return (-w[ref._index(S)], S)
        if rule == "aff":
            return (-w[ref._index(S)], rankmap[S], S)
        if rule == "afffirst":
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
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            if rule == "none":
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

    # ---- 诊断段：23 骨架 B 侧注入普查（16 步 apply 计数，无测量） ----
    census = {}
    for S in r.SK:
        _, log = run_arm(tasks_b, s0, tuple(S), 16, "none")
        census[str(list(S))] = sum(1 for x in log if x is not None)
    print("census", json.dumps(census, ensure_ascii=False), flush=True)

    # ---- 基线与臂 ----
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
    for inj in (BAD, HET):
        a = f"inj{list(inj)}"
        logic[f"W1_takeover_{a}"] = lv(f"{a}-none") < Fraction(base_lv)
        logic[f"W2_afffirst_rescues_{a}"] = lv(f"{a}-afffirst") > lv(f"{a}-none")
        logic[f"W3_aff_not_better_{a}"] = lv(f"{a}-aff") <= lv(f"{a}-afffirst")
    logic["W4_rescue_is_truth_inj"] = lv(f"inj{list(TRUTH_B)}-none") >= max(
        lv(f"inj{list(BAD)}-none"), lv(f"inj{list(HET)}-none"))

    result = {
        "schema": "sidequest-b-world-v1",
        "note": "旁路：B 世界复现；非主线判词，不占编号/锁。",
        "setup": {
            "s0_hash": ref.behavior_hash(s0[0], s0[1]),
            "b_block": [B_BLOCK[0], B_BLOCK[-1] + 1],
            "b_holdout": [B_HOLDOUT[0], B_HOLDOUT[-1] + 1],
            "truth_b": list(TRUTH_B), "evname": EVNAME,
            "proposer": "PEAKED-A（唯一峰值出题器，峰在 (4,3,0)，对 B 为逆向偏置）",
            "lambda": LAM, "K": d7.D7_K, "abstain": d7.D7_ABSTAIN,
            "inj_skeletons": [list(S) for S in INJ_SKELETONS],
            "rules": list(RULES),
        },
        "base": {"level": base_lv},
        "census_apply16": census,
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
