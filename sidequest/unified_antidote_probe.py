"""旁路第十一题：统一解药选型——afffirst 骨架级装置 vs 类级载体，跨同类/异类接管者同场对照。

第十题证明：N=16 完全接管下，换 tie-break（aff/mdl）无效、afffirst（证据亲和主导 w）
仍救回 0.685——但只测了同类注入 (2,1,0)。第九题证明：类级载体对异类接管者 (3,1,0)
几乎失效（救回 16.9%/17.5%）。两者合起来留下一个尖锐问号：

  **afffirst 对异类接管者是否也有效？若是，单一骨架级装置即可通吃两个 regime，
  Z-1 正式预注册只需要一个装置，且不依赖「接管者与真骨架同类」这一脆弱前提。**

设计（2 场景 × 5 臂，注入窗均为 D13 原样 16 步独占注入）：
  场景 same   注入 (2,1,0)（同类接管者，Z1/第十题锚点）
  场景 hetero 注入 (3,1,0)（异类接管者，第九题锚点）

  臂（后 48 步规则）：
    skel-none      骨架级 w，rank=(-w,S) —— 塌陷基线（两场景各有信任根）
    class-mdl      类级 w_f + MDL 类内排序 —— 阶段7/9 锚点（同类强/异类弱）
    skel-afffirst  骨架级 w，rank=(证据亲和位次, -w, S) —— 第十题装置推广到异类
    class-evgaff   类级 w_f + 证据引导采样(λ_e=12) + 亲和主导排序 —— 混合装置
    skel-rescue    注入真骨架 (4,3,0) —— 上界对照

  测量：留出 4864-5664 / E3 / UNIFORM / 800；skel 臂用骨架 lex 口径，
  class 臂用类级 rank_mdl 口径（与阶段7/9 一致，类型内中性）。

信任根：
  same   skel-none 末态 hash == da1dae2f...（D13 R2 冻结），level == 7/50
  hetero skel-none 末态 hash == 87ee2167...（第九题冻结），level == 29/200

用法：python unified_antidote_probe.py run --out <path>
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
sys.path.insert(0, str(ROOT / "sidequest"))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402
import z1_mitigation_probe as z1  # noqa: E402

TRUTH = (4, 3, 0)
SAME = (2, 1, 0)
HETERO = (3, 1, 0)
LAM = z1.LAM
LAM_E = z1.LAM_E
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
ARMS = ("skel-none", "class-mdl", "skel-afffirst", "class-evgaff", "skel-rescue")
SCENARIOS = (("same", SAME), ("hetero", HETERO))
D13_R2_HASH = z1.D13_R2_HASH
D13_R2_LEVEL = z1.D13_R2_LEVEL
HETERO_NONE_HASH = "87ee21676550cf46eeaba95966e70fd42085efa2709397c3a100f64df2f3dbf2"
HETERO_NONE_LEVEL = "29/200"


# ---------- 证据亲和（与 tiebreak_probe 同口径，独立实现） ----------

def evidence_signals(points):
    sig = {}
    for S in r.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    rankmap = {S: i for i, S in enumerate(order)}
    return sig, rankmap


def rank_skel_afffirst(pool, w, rankmap):
    def key(raw):
        S = tuple(raw)
        return (rankmap[S], -w[ref._index(S)], S)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d13.D13_K])


def rank_class_afffirst(pool, wf, rankmap):
    def key(raw):
        S = tuple(raw)
        return (rankmap[S], -wf[d8.FEATURES.index(d8._feat(S))], S)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d8.D8_K])


# ---------- 后 48 步各臂 ----------

def run_post(arm, tasks, indices, state_inj, inj_skel):
    apply_skel = []
    state = state_inj
    for idx in indices[z1.INJ_LEN:]:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, "E3", "adaptive", seed)

        if arm.startswith("skel-"):
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            if arm == "skel-afffirst":
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                _, rankmap = evidence_signals(points)
                chosen = rank_skel_afffirst(pool, state[1], rankmap)
            else:
                chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
            applied = trace.applied_graph
            wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
            skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
            state = d7.transition(state, applied, skel)
            if skel is not None:
                apply_skel.append(skel)
        else:  # class-mdl / class-evgaff
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            if arm == "class-evgaff":
                aff = z1.evidence_aff(points)
                pool = z1.sample_evguide(d8.PROPOSERS["PEAKED-A"], state[1], aff, seed)
                _, rankmap = evidence_signals(points)
                chosen = rank_class_afffirst(pool, state[1], rankmap)
            else:  # class-mdl 走 z1 原样
                return z1.run_post(arm, tasks, indices, state_inj)
            snap = d8.holdout_snapshot_f(state)
            trace, built = d8._call_loop_f(snap["state"][0], ev, chosen, "PEAKED-A", False, d8.D8_ABSTAIN)
            applied = trace.applied_graph
            wins = [j for j, rep in enumerate(trace.validations) if rep.passed]
            skel = None
            if applied is not None and wins:
                skel = tuple(built[wins[0]][0])
                apply_skel.append(skel)
            state = d8.transition_f(state, applied, skel)
    return state, apply_skel


# ---------- 读数 ----------

def w_readout(arm, state):
    if arm.startswith("skel-"):
        w = state[1]
        return {"w_210": int(w[ref._index(SAME)]), "w_310": int(w[ref._index(HETERO)]),
                "w_430": int(w[ref._index(TRUTH)]), "w_total": int(sum(w))}
    c_bad = d8.FEATURES.index(d8._feat(SAME))
    c_het = d8.FEATURES.index(d8._feat(HETERO))
    c_true = d8.FEATURES.index(d8._feat(TRUTH))
    return {"wf_same_class": int(state[1][c_bad]), "wf_hetero_class": int(state[1][c_het]),
            "wf_true_class": int(state[1][c_true])}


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

    base = z1.measure("skel-none", s0, tasks)
    print("base", base["level"], flush=True)

    cells = {}
    anchors = {}
    for scen, inj_skel in SCENARIOS:
        s_inj = z1.run_inject(tasks, r2idx, s0, inj_skel)
        inj_hash = ref.behavior_hash(s_inj[0], s_inj[1])
        print(scen, "inject", inj_skel, "hash", inj_hash[:16], flush=True)
        for arm in ARMS:
            if arm == "skel-rescue":
                s_inj_true = z1.run_inject(tasks, r2idx, s0, TRUTH)
                state, apply_skel = run_post("skel-none", tasks, r2idx, s_inj_true, TRUTH)
            elif arm.startswith("class-"):
                state = (s_inj[0], z1.skel_to_class(s_inj[1]), s_inj[2])
                state, apply_skel = run_post(arm, tasks, r2idx, state, inj_skel)
            else:
                state, apply_skel = run_post(arm, tasks, r2idx, s_inj, inj_skel)
            cnt = Counter(S for S in apply_skel if S is not None)
            m = z1.measure(arm, state, tasks)
            if arm.startswith("skel-"):
                m["state_hash"] = ref.behavior_hash(state[0], state[1])
            m["w_readout"] = w_readout(arm, state)
            m["apply_n"] = len(apply_skel)
            m["apply_inj"] = cnt[inj_skel]
            m["apply_true"] = cnt[TRUTH]
            m["apply_top"] = [[list(S), c] for S, c in cnt.most_common(6)]
            cells[f"{scen}-{arm}"] = m
            print(scen, arm, "level=", m["level"], "w=", m["w_readout"],
                  "apply_inj=", cnt[inj_skel], flush=True)
        anchors[f"{scen}-inject_hash"] = inj_hash

    # 信任根
    logic = {
        "T0_s0_hash_ok": True,
        "T1_same_none_hash": cells["same-skel-none"].get("state_hash") == D13_R2_HASH,
        "T1_same_none_level": cells["same-skel-none"]["level"] == D13_R2_LEVEL,
        "T2_hetero_none_hash": cells["hetero-skel-none"].get("state_hash") == HETERO_NONE_HASH,
        "T2_hetero_none_level": cells["hetero-skel-none"]["level"] == HETERO_NONE_LEVEL,
        "U1_afffirst_rescues_hetero":
            Fraction(cells["hetero-skel-afffirst"]["level"]) > Fraction(cells["hetero-skel-none"]["level"]),
        "U2_afffirst_rescues_same":
            Fraction(cells["same-skel-afffirst"]["level"]) > Fraction(cells["same-skel-none"]["level"]),
        "U3_hybrid_beats_classmdl_hetero":
            Fraction(cells["hetero-class-evgaff"]["level"]) > Fraction(cells["hetero-class-mdl"]["level"]),
        "U4_afffirst_unified_best":
            Fraction(cells["hetero-skel-afffirst"]["level"]) >= Fraction(cells["hetero-class-mdl"]["level"])
            and Fraction(cells["same-skel-afffirst"]["level"]) >= Fraction(cells["same-class-mdl"]["level"]),
        "U5_no_exceed_rescue": all(
            Fraction(cells[f"{s}-{a}"]["level"]) <= Fraction(cells[f"{s}-skel-rescue"]["level"])
            for s, _ in SCENARIOS for a in ARMS if a != "skel-rescue"),
    }
    # 救回率
    rescue_rates = {}
    for scen, _ in SCENARIOS:
        none_lv = Fraction(cells[f"{scen}-skel-none"]["level"])
        rescue_lv = Fraction(cells[f"{scen}-skel-rescue"]["level"])
        for arm in ("class-mdl", "skel-afffirst", "class-evgaff"):
            lv = Fraction(cells[f"{scen}-{arm}"]["level"])
            rescue_rates[f"{scen}-{arm}"] = (
                str((lv - none_lv) / (rescue_lv - none_lv)) if rescue_lv != none_lv else "n/a")

    result = {
        "schema": "sidequest-unified-antidote-v1",
        "note": "旁路选型对照：afffirst vs 类级载体，跨同类/异类接管者；Z-1 正式预注册输入；非主线判词。",
        "setup": {
            "s0_hash": d13.D13_HASH_S0, "inject_block": [r2idx[0], r2idx[-1] + 1],
            "inject_len": z1.INJ_LEN, "holdout": list(d13.D13_HOLDOUT),
            "readout": "A|E3|UNIFORM", "lambda": LAM, "lam_e": LAM_E, "K": d13.D13_K,
            "base_level": base["level"],
            "scenarios": [[s, list(k)] for s, k in SCENARIOS],
            "arms": list(ARMS),
            "anchors": {"d13_r2_hash": D13_R2_HASH, "d13_r2_level": D13_R2_LEVEL,
                        "hetero_none_hash": HETERO_NONE_HASH, "hetero_none_level": HETERO_NONE_LEVEL},
        },
        "base": base,
        "anchors_observed": anchors,
        "cells": cells,
        "rescue_rates": rescue_rates,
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
