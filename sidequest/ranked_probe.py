"""旁路第三阶段：类内排序键从字典序换成"证据可解释性 + 可识别性(MDL)"重排。

背景（前两阶段）：
  阶段1：骨架级 w 跨世界归零主因=经验身份指错对象（B-aligned oracle 救回，D≈0.294）。
  阶段2：类级 w_f 自动对齐 A→B，类内字典序使其卡在 D≈0.1175。
  诊断（diag_gates）：世界B证据下家族骨架 (2,1,0) 与真骨架 (3,2,0) 都是 unique、
    都过四关；字典序让 (2,1,0) 恒抢 passed[0] → quality=0。但真骨架系数 L1 系统性更小
    （67 vs 187 等）——不依赖真值标签的接地信号。

本实验（隔离排序效应，固定同一张养成后的类级 w_f 与图 G_Af）：
  类内排序键 ∈ {lex, cred, mdl}：
    lex  = (-wf[类], S字典序)                       → stage2 基线
    cred = (-wf[类], status分级, S)                 → 证据可解释性
    mdl  = (-wf[类], status分级, 系数L1, S)         → + 可识别性平手打破（核心）
  另设 base（wf=0 + lex）作为统一 D 基线。
  骨架 oracle 上界（阶段1 已冻结 D≈0.294）在报告中参照，不重跑。

测量：世界B留出 800、K=3、abstain=False（与 stage2/D8 同口径）。
判据（描述性，非主线门）：
  T1 重排有效：两出题器 D(mdl) > D(lex)
  T2 证据分级单独够否：D(cred) vs D(lex)（预期≈，因两者同类都 unique）
  T3 真骨架上位：mdl 下 applied==(3,2,0) 的比例 > lex 下
用法：python ranked_probe.py run --out <path>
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
K = d8.D8_K
BIG = 10 ** 9
STATUS_TIER = {"unique": 0, "family": 1, "inconsistent": 2}
MODES = ("lex", "cred", "mdl")
PROPOSERS = ("PEAKED-A", "UNIFORM")


def _mean(xs):
    return Fraction(sum(xs), len(xs)) if xs else Fraction(0)


def rank_ranked(skeletons, wf, points, mode, k=K):
    """类级 wf 优先 + 类内按 mode 重排。points 为当前证据的 (r,m) 列表。"""
    def key(raw):
        S = tuple(raw)
        cls_w = wf[d8.FEATURES.index(d8._feat(S))]
        if mode == "lex":
            return (-cls_w, S)
        st, co = r.skeleton_status(points, S)
        tier = STATUS_TIER[st]
        if mode == "cred":
            return (-cls_w, tier, S)
        # mdl：系数 L1 平手打破；无唯一系数（family/inconsistent）排后
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        return (-cls_w, tier, l1, S)
    return tuple(sorted((tuple(S) for S in skeletons), key=key)[:k])


def measure_ranked(state, tasks, indices, proposer, mode, lam=LAM):
    """留出测量：深拷贝+rollback 不反馈；记录 applied_skel 与四关通过结构。"""
    hits = []
    for idx in indices:
        task = tasks[idx]
        seed = ref.task_seed(proposer, task["world"], EVNAME, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EVNAME, "adaptive", seed)
        # skeleton_status 走整数 gcd，用原始观测值（与 check_grounding.py 口径一致）
        points = [(e.observations["r"], e.expected["m"]) for e in ev]
        pool = d8.sample_skels_tilted_f(d8.PROPOSERS[proposer], state[1], seed, lam)
        chosen = rank_ranked(pool, state[1], points, mode)
        snap = d8.holdout_snapshot_f(state)
        trace, built = d8._call_loop_f(snap["state"][0], ev, chosen, proposer, True, d8.D8_ABSTAIN)
        if d8.behavior_hash_f(snap["state"][0], snap["state"][1]) != snap["behavior_hash_before"]:
            raise d8.ApparatusError("留出测量改变了状态：不反馈断言失败")
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        wins = [j for j, rep in enumerate(trace.validations) if rep.passed]
        applied_skel = None
        if trace.applied_graph is not None and wins:
            applied_skel = tuple(built[wins[0]][0])
        hits.append({
            "task": task["id"],
            "hit": ref.quality_of(desc, task["truths"]),
            "applied_skel": list(applied_skel) if applied_skel else None,
            "n_passed": len(wins),
            "chosen": [list(S) for S in chosen],
        })
    return hits


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks_a, tasks_b = d7._tasks()
    idx = range(*HOLDOUT_B)

    # 养成：世界A、PEAKED-A、类级 w_f，真实养成（无 oracle）
    s0f = (tasks_a[BLOCK[0]]["wrong"], tuple(0 for _ in d8.FEATURES), 0)
    st_f, rec_f = d8.run_steps_f(tasks_a, range(*BLOCK), "A", EVNAME, "PEAKED-A", s0f, lam=LAM)
    g_Af, wf = st_f[0], st_f[1]
    cls_ab = d8._feat(TRUTH_A)
    wa_cls = wf[d8.FEATURES.index(cls_ab)]
    if wa_cls <= 0:
        raise d8.ApparatusError(f"类级养成未使共享类计数为正：{wa_cls}")

    base_state = (g_Af, tuple(0 for _ in d8.FEATURES), 0)
    arm_state = (g_Af, wf, 0)

    cells = {}
    for prop in PROPOSERS:
        # base：wf=0 + lex
        b = measure_ranked(base_state, tasks_b, idx, prop, "lex")
        cells[f"{prop}|base"] = {"level": str(_mean([h["hit"] for h in b])), "n": len(b)}
        for mode in MODES:
            hits = measure_ranked(arm_state, tasks_b, idx, prop, mode)
            applied_true = sum(1 for h in hits if tuple(h["applied_skel"] or ()) == TRUTH_B)
            applied_family = sum(1 for h in hits if tuple(h["applied_skel"] or ()) == (2, 1, 0))
            cells[f"{prop}|{mode}"] = {
                "level": str(_mean([h["hit"] for h in hits])),
                "n": len(hits),
                "applied_true": applied_true,
                "applied_family": applied_family,
                "applied_none": sum(1 for h in hits if h["applied_skel"] is None),
            }

    deltas = {}
    for prop in PROPOSERS:
        b = Fraction(cells[f"{prop}|base"]["level"])
        for mode in MODES:
            deltas[f"{prop}|{mode}"] = str(Fraction(cells[f"{prop}|{mode}"]["level"]) - b)

    result = {
        "schema": "sidequest-ranked-probe-v1",
        "note": "旁路探索，非主线判词；不升级/降级任何 D 门；不改 src/results/docs/状态/锁。",
        "setup": {
            "truth_A": list(TRUTH_A), "truth_B": list(TRUTH_B),
            "shared_class": list(cls_ab), "holdout_B": list(HOLDOUT_B),
            "evname": EVNAME, "lambda": LAM, "K": K, "abstain": d8.D8_ABSTAIN,
            "proposers": list(PROPOSERS), "modes": list(MODES),
            "ranking_keys": {
                "lex": "(-wf[class], S)",
                "cred": "(-wf[class], status_tier, S)",
                "mdl": "(-wf[class], status_tier, coeff_L1, S)",
            },
            "status_tier": STATUS_TIER,
            "fixed_arm": "所有 arm 共用同一张养成后图 G_Af 与同一类级 w_f，只换类内排序键",
            "tasks_b_n": len(tasks_b),
        },
        "w_audit": {
            "class_w_at_shared": wa_cls,
            "class_ledger_len": len(rec_f),
        },
        "cells": cells,
        "deltas": deltas,
        "query_logic": {
            "T1_mdl_beats_lex": all(
                Fraction(deltas[f"{p}|mdl"]) > Fraction(deltas[f"{p}|lex"])
                for p in PROPOSERS),
            "T2_cred_beats_lex": all(
                Fraction(deltas[f"{p}|cred"]) > Fraction(deltas[f"{p}|lex"])
                for p in PROPOSERS),
            "T3_true_skeleton_promoted": all(
                cells[f"{p}|mdl"]["applied_true"] > cells[f"{p}|lex"]["applied_true"]
                for p in PROPOSERS),
        },
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "event": "RANKED_PROBE_WRITTEN", "out": args.out,
        "class_w": wa_cls,
        "T1": result["query_logic"]["T1_mdl_beats_lex"],
        "T2": result["query_logic"]["T2_cred_beats_lex"],
        "T3": result["query_logic"]["T3_true_skeleton_promoted"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
