"""旁路第四阶段：MDL 距 oracle 的剩余差距瓶颈分解。

阶段3 结果：类级+MDL 的 D=0.194/0.225，达骨架 oracle(0.294/0.360) 的 66%/63%。
本实验把差距拆成三层，逐任务记录：
  1) 入池层：pool 是否含真骨架 (3,2,0) —— 采样瓶颈
  2) 排序层：chosen(=top3) 是否含真骨架、applied 是谁 —— 排序瓶颈
  3) 复现层：applied 后 quality_of 是否命中（函数等价，非骨架恒等）—— 系数瓶颈

臂（固定同一张养成后图 G_Af，只变 w 载体 / 排序键 / 是否强制入池）：
  skel-base     骨架级 w=0 + lex
  skel-Baligned 骨架级 oracle（阶段1上界）
  class-lex     类级 w_f + lex（阶段2）
  class-mdl     类级 w_f + mdl（阶段3）
  class-force   类级 w_f + mdl + 强制真骨架入池（诊断对照，量化入池率上限）

判据（描述性，非主线门）：
  G1 入池瓶颈：class-mdl 的 pool_has_truth < skel-Baligned 的
  G2 入池上限：class-force 的 level > class-mdl 的（强制入池能救回多少）
  G3 复现残余：class-force 的 level < skel-Baligned 的（入池外的剩余差距）

用法：python gap_probe.py run --out <path>
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
ARMS = ("skel-base", "skel-Baligned", "class-lex", "class-mdl", "class-force")
PROPOSERS = ("PEAKED-A", "UNIFORM")


def _mean(xs):
    return Fraction(sum(xs), len(xs)) if xs else Fraction(0)


def rank_mdl(skeletons, wf, points, k=3):
    def key(raw):
        S = tuple(raw)
        cw = wf[d8.FEATURES.index(d8._feat(S))]
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        return (-cw, STATUS_TIER[st], l1, S)
    return tuple(sorted((tuple(S) for S in skeletons), key=key)[:k])


def measure(graph, w, w_kind, tasks, indices, proposer, arm):
    """逐任务三层诊断。w_kind ∈ {skel,class}。"""
    hits = []
    for idx in indices:
        task = tasks[idx]
        seed = ref.task_seed(proposer, task["world"], EVNAME, task["id"])
        ev, _ = ref.interaction_evidence(graph, task, EVNAME, "adaptive", seed)
        points = [(e.observations["r"], e.expected["m"]) for e in ev]

        if w_kind == "skel":
            pool = d7.sample_skels_tilted(d7.PROPOSERS[proposer], w, seed, LAM)
            chosen = ref.rank_candidates(pool, w, d7.D7_K)
        else:
            pool = d8.sample_skels_tilted_f(d8.PROPOSERS[proposer], w, seed, LAM)
            if arm == "class-force" and TRUTH_B not in [tuple(S) for S in pool]:
                # 强制入池：替换池中第一个非真骨架（保持池大小）
                replace_at = next((i for i, S in enumerate(pool) if tuple(S) != TRUTH_B), None)
                pool = list(pool)
                pool[replace_at] = TRUTH_B
                pool = tuple(pool)
            if arm in ("class-lex", "class-force"):
                chosen = d8.rank_f(pool, w, d8.D8_K)
            else:
                chosen = rank_mdl(pool, w, points, d8.D8_K)

        state = (graph, w, 0)
        if w_kind == "skel":
            snap = ref.holdout_snapshot(state)
            trace, built = ref._call_loop(snap["state"][0], ev, chosen, proposer, True, d7.D7_ABSTAIN)
        else:
            snap = d8.holdout_snapshot_f(state)
            trace, built = d8._call_loop_f(snap["state"][0], ev, chosen, proposer, True, d8.D8_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        wins = [j for j, rep in enumerate(trace.validations) if rep.passed]
        applied = tuple(built[wins[0]][0]) if (trace.applied_graph is not None and wins) else None

        pool_set = {tuple(S) for S in pool}
        chosen_set = {tuple(S) for S in chosen}
        hits.append({
            "task": task["id"],
            "hit": ref.quality_of(desc, task["truths"]),
            "pool_has_truth": int(TRUTH_B in pool_set),
            "chosen_has_truth": int(TRUTH_B in chosen_set),
            "applied_true": int(applied == TRUTH_B),
            "applied_family": int(applied == (2, 1, 0)),
            "applied_none": int(applied is None),
        })
    return hits


def agg(hits):
    n = len(hits)
    pool = sum(h["pool_has_truth"] for h in hits)
    chosen = sum(h["chosen_has_truth"] for h in hits)
    app_true = sum(h["applied_true"] for h in hits)
    app_fam = sum(h["applied_family"] for h in hits)
    app_none = sum(h["applied_none"] for h in hits)
    hit = sum(h["hit"] for h in hits)
    # 条件命中：入池 vs 未入池
    hp = [h["hit"] for h in hits if h["pool_has_truth"]]
    hn = [h["hit"] for h in hits if not h["pool_has_truth"]]
    return {
        "level": str(Fraction(hit, n)),
        "pool_has_truth": str(Fraction(pool, n)),
        "chosen_has_truth": str(Fraction(chosen, n)),
        "applied_true": app_true,
        "applied_family": app_fam,
        "applied_none": app_none,
        "hit_given_pool": str(_mean(hp)),
        "hit_given_nopool": str(_mean(hn)),
        "n_pool": len(hp), "n_nopool": len(hn),
        "n": n,
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks_a, tasks_b = d7._tasks()
    idx = range(*HOLDOUT_B)

    # 骨架级养成（世界A，PEAKED-A），阶段1口径
    s0 = (tasks_a[BLOCK[0]]["wrong"], ref.empty_w(), 0)
    st_skel, _ = d7.run_steps(tasks_a, range(*BLOCK), "A", EVNAME, "PEAKED-A", s0, lam=LAM)
    g_skel, w_skel = st_skel[0], st_skel[1]
    w_align = list(w_skel)
    c = w_align[ref._index(TRUTH_A)]
    w_align[ref._index(TRUTH_A)] = 0
    w_align[ref._index(TRUTH_B)] = w_align[ref._index(TRUTH_B)] + c
    w_align = tuple(w_align)

    # 类级养成（世界A，PEAKED-A），阶段2/3口径
    s0f = (tasks_a[BLOCK[0]]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    st_f, _ = d8.run_steps_f(tasks_a, range(*BLOCK), "A", EVNAME, "PEAKED-A", s0f, lam=LAM)
    g_f, wf = st_f[0], st_f[1]

    configs = {
        "skel-base": (g_f, ref.empty_w(), "skel"),   # 固定同图 G_Af
        "skel-Baligned": (g_f, w_align, "skel"),
        "class-lex": (g_f, wf, "class"),
        "class-mdl": (g_f, wf, "class"),
        "class-force": (g_f, wf, "class"),
    }

    cells = {}
    for prop in PROPOSERS:
        for arm in ARMS:
            g, w, kind = configs[arm]
            cells[f"{prop}|{arm}"] = agg(measure(g, w, kind, tasks_b, idx, prop, arm))

    result = {
        "schema": "sidequest-gap-probe-v1",
        "note": "旁路探索，非主线判词；不升级/降级任何 D 门；不改 src/results/docs/状态/锁。",
        "setup": {
            "truth_A": list(TRUTH_A), "truth_B": list(TRUTH_B),
            "holdout_B": list(HOLDOUT_B), "evname": EVNAME, "lambda": LAM,
            "proposers": list(PROPOSERS), "arms": list(ARMS),
            "fixed_graph": "所有臂固定同一张类级养成后图 G_Af，隔离图因素，只变 w/排序/入池",
            "class_w_at_shared": wf[d8.FEATURES.index(d8._feat(TRUTH_A))],
            "skeleton_w_at_A": w_skel[ref._index(TRUTH_A)],
            "skeleton_w_align_at_B": w_align[ref._index(TRUTH_B)],
            "force_pool_note": "class-force 强制真骨架入池，人为 oracle 诊断对照，非系统能力",
        },
        "cells": cells,
        "gap_logic": {
            "G1_pool_bottleneck": all(
                Fraction(cells[f"{p}|class-mdl"]["pool_has_truth"])
                < Fraction(cells[f"{p}|skel-Baligned"]["pool_has_truth"])
                for p in PROPOSERS),
            "G2_force_pool_helps": all(
                Fraction(cells[f"{p}|class-force"]["level"])
                > Fraction(cells[f"{p}|class-mdl"]["level"])
                for p in PROPOSERS),
            "G3_residual_after_force": all(
                Fraction(cells[f"{p}|class-force"]["level"])
                < Fraction(cells[f"{p}|skel-Baligned"]["level"])
                for p in PROPOSERS),
        },
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "event": "GAP_PROBE_WRITTEN", "out": args.out,
        "G1": result["gap_logic"]["G1_pool_bottleneck"],
        "G2": result["gap_logic"]["G2_force_pool_helps"],
        "G3": result["gap_logic"]["G3_residual_after_force"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
