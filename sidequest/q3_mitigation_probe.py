"""旁路：D12 Q3 错误骨架接管的缓解——主线 D13 明确不测的 w_f 载体/缓解/跨世界。

严格固定 D12 的 Q3 养成流程（同一批 8192 任务、同一 s0 重建、同一 Q3 块 7744-7808、
同一留出块 4864-5664、UNIFORM 留出、λ=1、K=3、abstain=False），只替换养成/测量机制。

臂（同一 s0，各自独立养成 64 步）：
  skel-D12    骨架级 w（D12 原样）—— 预期复现塌陷：40/58 apply 给 (2,1,0)
  class-lex   类级 w_f + 字典序排序（阶段2）
  class-mdl   类级 w_f + MDL 类内排序（阶段3，攻击 tie-break 塌陷点）
  class-evg   类级 w_f + MDL + 证据引导采样 λ_e=12（阶段5，全工具）
  skel-Baligned 骨架级 oracle（w 平移到真骨架）—— 上界对照，纯诊断非系统能力

每臂记录：Q3 养成期 apply 骨架分布（证明 (2,1,0) 接管是否被阻止）、
末态 w 关键计数、留出 800 level / pool_has_truth。

判据（描述性，非主线门）：
  M1 塌陷复现：skel-D12 的 (2,1,0) apply 次数 >= 30（D12 冻结 40）
  M2 缓解成立：class-mdl / class-evg 的留出 level > skel-D12 且 (2,1,0) apply 次数显著下降
  M3 不越上界：所有缓解臂 level <= skel-Baligned

用法：python q3_mitigation_probe.py run --out <path>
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
import a_0970_d8_driver as d8  # noqa: E402
import a_0984_d12_driver as d12  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH_A = (4, 3, 0)
TRUTH_B = (3, 2, 0)
BAD = (2, 1, 0)
Q3 = range(7744, 7808)
HOLDOUT = range(4864, 5664)
EVNAME = "E3"
LAM = d7.LAMBDA
LAM_E = 12
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
ARMS = ("skel-D12", "class-lex", "class-mdl", "class-evg", "skel-Baligned")


def evidence_aff(points):
    sc = []
    for S in d8.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sc.append((TIER[st], l1, S))
    sc.sort()
    return {S: Fraction(1, 1 + i) for i, (_, _, S) in enumerate(sc)}


def sample_evguide(probs, wf, aff, seed):
    left = {S: probs[S] * (1 + LAM * wf[d8.FEATURES.index(d8._feat(S))]) * (1 + LAM_E * float(aff[S]))
            for S in d8.SK}
    rng = random.Random(seed)
    out = []
    for _ in range(d8.BUDGET_D8["pool_size"]):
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


def rank_mdl(pool, wf, points):
    def key(raw):
        S = tuple(raw)
        cw = wf[d8.FEATURES.index(d8._feat(S))]
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        return (-cw, TIER[st], l1, S)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d8.D8_K])


def train_arm(arm, tasks, s0):
    """养成 64 步，返回末态与逐骨架 apply 记录。"""
    apply_skel = []
    if arm in ("skel-D12", "skel-Baligned"):
        st, recs = d7.run_steps(tasks, Q3, "A", EVNAME, "PEAKED-A", s0, lam=LAM)
        apply_skel = [tuple(rec["skeleton"]) for rec in recs if rec.get("applied") and rec.get("skeleton")]
        if arm == "skel-Baligned":
            # 骨架级 oracle：养成轨迹不变，事后把错误骨架 (2,1,0) 的计数平移到真骨架 (4,3,0)
            # ——「如果经验记对了对象」的记账上界诊断，非系统能力
            w = list(st[1])
            bad_c = w[ref._index(BAD)]
            w[ref._index(BAD)] = 0
            w[ref._index(TRUTH_A)] = w[ref._index(TRUTH_A)] + bad_c
            return (st[0], tuple(w), st[2]), apply_skel
        return st, apply_skel
    # 类级养成：复刻 run_steps_f 但用可切换的采样/排序
    s0f = (s0[0], tuple(0 for _ in d8.FEATURES), 0)
    state = s0f
    for idx in Q3:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], EVNAME, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EVNAME, "adaptive", seed)
        points = [(e.observations["r"], e.expected["m"]) for e in ev]
        if arm == "class-evg":
            aff = evidence_aff(points)
            pool = sample_evguide(d8.PROPOSERS["PEAKED-A"], state[1], aff, seed)
            chosen = rank_mdl(pool, state[1], points)
        else:
            pool = d8.sample_skels_tilted_f(d8.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            chosen = (d8.rank_f(pool, state[1], d8.D8_K) if arm == "class-lex"
                      else rank_mdl(pool, state[1], points))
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


def _align_w(w):
    out = list(w)
    c = out[ref._index(TRUTH_A)]
    out[ref._index(TRUTH_A)] = 0
    out[ref._index(TRUTH_B)] = out[ref._index(TRUTH_B)] + c
    return tuple(out)


def measure_arm(arm, state, tasks):
    """留出 800 测量。skel 用主线 measure_holdout，class 用类级测量。"""
    hits = []
    for idx in HOLDOUT:
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], EVNAME, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EVNAME, "adaptive", seed)
        if arm in ("skel-D12", "skel-Baligned"):
            pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
            chosen = ref.rank_candidates(pool, state[1], d7.D7_K)
            snap = ref.holdout_snapshot(state)
            trace, _ = ref._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        else:
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            if arm == "class-evg":
                aff = evidence_aff(points)
                pool = sample_evguide(d8.PROPOSERS["UNIFORM"], state[1], aff, seed)
            else:
                pool = d8.sample_skels_tilted_f(d8.PROPOSERS["UNIFORM"], state[1], seed, LAM)
            chosen = (d8.rank_f(pool, state[1], d8.D8_K) if arm == "class-lex"
                      else rank_mdl(pool, state[1], points))
            snap = d8.holdout_snapshot_f(state)
            trace, _ = d8._call_loop_f(snap["state"][0], ev, chosen, "UNIFORM", True, d8.D8_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append({"hit": ref.quality_of(desc, task["truths"]),
                     "pool_has_truth": int(TRUTH_A in {tuple(S) for S in pool})})
    n = len(hits)
    hit = sum(h["hit"] for h in hits)
    pool = sum(h["pool_has_truth"] for h in hits)
    return {"level": str(Fraction(hit, n)), "pool_has_truth": str(Fraction(pool, n)), "n": n}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = d12.gen_tasks("A", d12.D12_TASKS, d12.TASK_SEEDS["A"])
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d12._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == d12.D12_HASH_S0, "s0 哈希不符"

    cells = {}
    for arm in ARMS:
        state, apply_skel = train_arm(arm, tasks, s0)
        cnt = Counter(apply_skel)
        m = measure_arm(arm, state, tasks)
        m["apply_n"] = len(apply_skel)
        m["apply_bad"] = cnt[BAD]
        m["apply_true"] = cnt[TRUTH_A]
        m["apply_top"] = [[list(S), c] for S, c in cnt.most_common(6)]
        cells[arm] = m
        print(arm, "level=", m["level"], "apply_bad=", cnt[BAD], "apply_true=", cnt[TRUTH_A])

    lv = lambda a: Fraction(cells[a]["level"])
    result = {
        "schema": "sidequest-q3-mitigation-v1",
        "note": "旁路探索，非主线判词；不升级/降级任何 D 门；不改 src/results/docs 编号/状态/锁。",
        "setup": {
            "s0_hash": d12.D12_HASH_S0, "q3_block": [7744, 7808],
            "holdout": [4864, 5664], "readout": "A|E3|UNIFORM", "lambda": LAM,
            "lam_e": LAM_E, "K": d8.D8_K, "abstain": d8.D8_ABSTAIN,
            "arms": list(ARMS),
            "d12_frozen": {"q3_applied": 58, "q3_apply_bad": 40, "q3_apply_true": 13,
                           "q3_level_Q3": "near base 133/800"},
        },
        "cells": cells,
        "query_logic": {
            "M1_collapse_reproduced": cells["skel-D12"]["apply_bad"] >= 30,
            "M2_mdl_mitigates": (lv("class-mdl") > lv("skel-D12")
                                 and cells["class-mdl"]["apply_bad"] < cells["skel-D12"]["apply_bad"]),
            "M2_evg_mitigates": (lv("class-evg") > lv("skel-D12")
                                 and cells["class-evg"]["apply_bad"] < cells["skel-D12"]["apply_bad"]),
            "M3_no_exceed_oracle": all(lv(a) <= lv("skel-Baligned")
                                       for a in ARMS if a != "skel-Baligned"),
        },
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"event": "Q3_MITIGATION_WRITTEN", "out": args.out,
                      "logic": result["query_logic"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
