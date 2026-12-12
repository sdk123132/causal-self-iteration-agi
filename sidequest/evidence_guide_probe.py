"""旁路第五阶段：证据引导采样——能否不靠 oracle 提升入池率。

阶段4 结论：入池率是主瓶颈（class-mdl 入池率 0.41/0.52 vs oracle 0.62/0.755），
强制真骨架入池(oracle)救回 71%/48%，但属人为注入。

本阶段问：证据在采样前已生成，能否用证据亲和度给骨架做骨架级额外倾斜，
不碰真值标签地提升真骨架入池率？

采样权重：p''(S) ∝ p(S)·(1+λ·w_f[f(S)])·(1+λ_e·aff(S))
  aff(S) = 1/(1+rank(S))，rank 来自证据点 (status分级, 系数L1) 排序
  —— 与阶段3 MDL 同信号，但前移到采样阶段（入池层而非排序层）。

臂（固定同一张类级养成图 G_Af，排序统一用阶段3的 mdl，隔离采样效应）：
  class-mdl       λ_e=0（阶段3/4 基线）
  evguide-2/6/12  叠加证据亲和度，三档强度 → 响应曲线
  evguide-pure    采样权重 ∝ aff（完全证据引导，诊断对照）
  skel-Baligned   骨架 oracle 上界（阶段1）

预期（待验证）：
  UNIFORM 中性先验 → 证据引导应显著提升入池率；
  PEAKED-A 强先验(0.9 压 A 骨架) → 乘数差可能不足以压过，提升有限。

判据（描述性，非主线门）：
  E1 入池提升：UNIFORM 下 evguide-12 的 pool_has_truth > class-mdl
  E2 命中提升：UNIFORM 下 evguide-12 的 level > class-mdl
  E3 先验抵抗：PEAKED-A 下 evguide-12 - class-mdl 的 level 增益 < UNIFORM 下的增益
  E4 不越上界：所有 evguide 臂 level ≤ skel-Baligned

用法：python evidence_guide_probe.py run --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO_DIR = ROOT / "logs" / "automation"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(AUTO_DIR))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402
import a_0872_driver as r  # noqa: E402

TRUTH_A = (4, 3, 0)
TRUTH_B = (3, 2, 0)
BLOCK = d7.D7_BLOCK
HOLDOUT_B = d7.D7_B_HOLDOUT
EVNAME = "E3"
LAM = d7.LAMBDA
BIG = 10 ** 9
STATUS_TIER = {"unique": 0, "family": 1, "inconsistent": 2}
POOL_SIZE = d8.BUDGET_D8["pool_size"]

ARMS = ("class-mdl", "evguide-2", "evguide-6", "evguide-12", "evguide-pure", "skel-Baligned")
LAMBDA_E = {"class-mdl": 0, "evguide-2": 2, "evguide-6": 6, "evguide-12": 12, "evguide-pure": None}
PROPOSERS = ("PEAKED-A", "UNIFORM")


def _mean(xs):
    return Fraction(sum(xs), len(xs)) if xs else Fraction(0)


def evidence_aff(points):
    """证据亲和度 aff(S)=1/(1+rank)，rank 由 (tier, L1) 排序。不碰真值标签。"""
    scored = []
    for S in d8.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        scored.append((STATUS_TIER[st], l1, S))
    scored.sort()
    return {S: Fraction(1, 1 + i) for i, (_, _, S) in enumerate(scored)}


def sample_evguide(probs, wf, aff, seed, lam, lam_e, pure=False):
    """复刻 sample_skels_tilted_f 逆 CDF，额外乘证据亲和度因子；无放回、同 seed、同 SK 顺序。"""
    if pure:
        left = {S: float(aff[S]) for S in d8.SK}
    else:
        left = {
            S: probs[S] * (1 + lam * wf[d8.FEATURES.index(d8._feat(S))]) * (1 + lam_e * float(aff[S]))
            for S in d8.SK
        }
    rng = random.Random(seed)
    out = []
    for _ in range(POOL_SIZE):
        x = rng.random() * sum(left.values())
        chosen = None
        for S in left:
            x -= left[S]
            if x <= 0:
                chosen = S
                break
        if chosen is None:
            chosen = list(left)[-1]
        out.append(chosen)
        del left[chosen]
    return out


def rank_mdl(skeletons, wf, points, k=3):
    def key(raw):
        S = tuple(raw)
        cw = wf[d8.FEATURES.index(d8._feat(S))]
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        return (-cw, STATUS_TIER[st], l1, S)
    return tuple(sorted((tuple(S) for S in skeletons), key=key)[:k])


def measure(graph, w, arm, tasks, indices, proposer, aff_cache):
    hits = []
    for idx in indices:
        task = tasks[idx]
        seed = ref.task_seed(proposer, task["world"], EVNAME, task["id"])
        ev, _ = ref.interaction_evidence(graph, task, EVNAME, "adaptive", seed)
        points = [(e.observations["r"], e.expected["m"]) for e in ev]

        if arm == "skel-Baligned":
            pool = d7.sample_skels_tilted(d7.PROPOSERS[proposer], w, seed, LAM)
            chosen = ref.rank_candidates(pool, w, d7.D7_K)
            state = (graph, w, 0)
            snap = ref.holdout_snapshot(state)
            trace, built = ref._call_loop(snap["state"][0], ev, chosen, proposer, True, d7.D7_ABSTAIN)
        else:
            aff = aff_cache[(proposer, task["id"])]
            lam_e = LAMBDA_E[arm]
            pure = arm == "evguide-pure"
            pool = sample_evguide(d8.PROPOSERS[proposer], w, aff, seed, LAM, lam_e, pure)
            chosen = rank_mdl(pool, w, points, d8.D8_K)
            state = (graph, w, 0)
            snap = d8.holdout_snapshot_f(state)
            trace, built = d8._call_loop_f(snap["state"][0], ev, chosen, proposer, True, d8.D8_ABSTAIN)

        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        wins = [j for j, rep in enumerate(trace.validations) if rep.passed]
        applied = tuple(built[wins[0]][0]) if (trace.applied_graph is not None and wins) else None
        pool_set = {tuple(S) for S in pool}
        hits.append({
            "task": task["id"],
            "hit": ref.quality_of(desc, task["truths"]),
            "pool_has_truth": int(TRUTH_B in pool_set),
            "applied_true": int(applied == TRUTH_B),
        })
    return hits


def agg(hits):
    n = len(hits)
    pool = sum(h["pool_has_truth"] for h in hits)
    hit = sum(h["hit"] for h in hits)
    app_true = sum(h["applied_true"] for h in hits)
    hp = [h["hit"] for h in hits if h["pool_has_truth"]]
    hn = [h["hit"] for h in hits if not h["pool_has_truth"]]
    return {
        "level": str(Fraction(hit, n)),
        "pool_has_truth": str(Fraction(pool, n)),
        "applied_true": app_true,
        "hit_given_pool": str(_mean(hp)),
        "hit_given_nopool": str(_mean(hn)),
        "n_pool": len(hp), "n_nopool": len(hn), "n": n,
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks_a, tasks_b = d7._tasks()
    idx = list(range(*HOLDOUT_B))

    # 固定同一张类级养成图 G_Af（阶段2/3/4 口径）
    s0f = (tasks_a[BLOCK[0]]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    st_f, _ = d8.run_steps_f(tasks_a, range(*BLOCK), "A", EVNAME, "PEAKED-A", s0f, lam=LAM)
    g_f, wf = st_f[0], st_f[1]

    # 骨架级 oracle（同阶段4）
    s0 = (tasks_a[BLOCK[0]]["wrong"], ref.empty_w(), 0)
    st_skel, _ = d7.run_steps(tasks_a, range(*BLOCK), "A", EVNAME, "PEAKED-A", s0, lam=LAM)
    g_skel, w_skel = st_skel[0], st_skel[1]
    w_align = list(w_skel)
    c = w_align[ref._index(TRUTH_A)]
    w_align[ref._index(TRUTH_A)] = 0
    w_align[ref._index(TRUTH_B)] = w_align[ref._index(TRUTH_B)] + c
    w_align = tuple(w_align)

    # 证据亲和度缓存：每个 (proposer, task) 算一次，所有臂复用
    aff_cache = {}
    for prop in PROPOSERS:
        for i in idx:
            task = tasks_b[i]
            seed = ref.task_seed(prop, task["world"], EVNAME, task["id"])
            ev, _ = ref.interaction_evidence(g_f, task, EVNAME, "adaptive", seed)
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            aff_cache[(prop, task["id"])] = evidence_aff(points)

    configs = {
        "class-mdl": (g_f, wf), "evguide-2": (g_f, wf), "evguide-6": (g_f, wf),
        "evguide-12": (g_f, wf), "evguide-pure": (g_f, wf),
        "skel-Baligned": (g_f, w_align),
    }

    cells = {}
    for prop in PROPOSERS:
        for arm in ARMS:
            g, w = configs[arm]
            cells[f"{prop}|{arm}"] = agg(measure(g, w, arm, tasks_b, idx, prop, aff_cache))

    def lv(p, a):
        return Fraction(cells[f"{p}|{a}"]["level"])
    def pl(p, a):
        return Fraction(cells[f"{p}|{a}"]["pool_has_truth"])

    result = {
        "schema": "sidequest-evidence-guide-probe-v1",
        "note": "旁路探索，非主线判词；不升级/降级任何 D 门；不改 src/results/docs/状态/锁。",
        "setup": {
            "truth_A": list(TRUTH_A), "truth_B": list(TRUTH_B),
            "holdout_B": list(HOLDOUT_B), "evname": EVNAME, "lambda": LAM,
            "proposers": list(PROPOSERS), "arms": list(ARMS),
            "lambda_e": {k: (v if v is not None else "pure") for k, v in LAMBDA_E.items()},
            "fixed_graph": "所有类级臂固定 G_Af；排序统一 mdl；只变采样阶段的证据亲和度强度",
            "aff_definition": "aff(S)=1/(1+rank(S)); rank 由证据点 (status分级, 系数L1) 排序, 不碰真值",
            "class_w_at_shared": wf[d8.FEATURES.index(d8._feat(TRUTH_A))],
            "skeleton_w_align_at_B": w_align[ref._index(TRUTH_B)],
        },
        "cells": cells,
        "query_logic": {
            "E1_pool_up_uniform": pl("UNIFORM", "evguide-12") > pl("UNIFORM", "class-mdl"),
            "E2_hit_up_uniform": lv("UNIFORM", "evguide-12") > lv("UNIFORM", "class-mdl"),
            "E3_prior_resistance": (lv("PEAKED-A", "evguide-12") - lv("PEAKED-A", "class-mdl"))
                                   < (lv("UNIFORM", "evguide-12") - lv("UNIFORM", "class-mdl")),
            "E4_no_exceed_oracle": all(
                lv(p, a) <= lv(p, "skel-Baligned") for p in PROPOSERS
                for a in ARMS if a != "skel-Baligned"),
        },
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "event": "EVIDENCE_GUIDE_WRITTEN", "out": args.out,
        "E1": result["query_logic"]["E1_pool_up_uniform"],
        "E2": result["query_logic"]["E2_hit_up_uniform"],
        "E3": result["query_logic"]["E3_prior_resistance"],
        "E4": result["query_logic"]["E4_no_exceed_oracle"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
