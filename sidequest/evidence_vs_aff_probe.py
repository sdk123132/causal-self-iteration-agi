"""旁路第二十一题：主线 D 层装置内，证据升级(E3→E6) vs afffirst 前缀的正面对照。

背景（对主线 D17/D20 前提的直接挑战）：
- D17 判：全 afffirst 正常系有代价 cost=0.04125 → afffirst 不得收编。
- D19a 判：S1/S2 检测器无判别力 → 条件化 afffirst 路线关闭。
- D20 预注册因此把「前 16 步 afffirst 前缀」当作唯一可部署方向。
- 但旁路 Q15/Q17/Q18 已证：3→4+ 点证据让冒名骨架 (2,1,0) 的可满足率从
  25/25 崩到 6-9/25，塌陷消失；且证据升级事后可逆、不碰排序层/w 语义。

本题问：在**主线同一装置**（s0=0973、Q1/Q3 块、800 留出 E3 UNIFORM 测量、
同一 lex/afffirst 函数对象）里，把养成证据从 E3 升到 E6，能否：
  1. 把 Q3 自发塌陷救回到 D>=9/20（对齐 D18 恢复门）；
  2. 在 Q1 正常系上零代价（D(Q1_up) >= D(Q1_none)，即升级不劣于基线）？
若两条都成立，则存在一条不碰排序层、不碰 w 语义、正常系无代价的解药，
直接推翻 D17/D20「afffirst 前缀是唯一可部署方向」的前提。

装置（逐字复用 a_1003_d18_driver，仅养成证据变体为旁路构造）：
  s0 读 0973_d9_run1.json（hash 0600253e…）；Q3 块 7744-7808、Q1 块 7616-7680；
  每步 seed=task_seed("PEAKED-A","A",variant,task.id)，variant∈{E3,E6}；
  E3 证据与主线逐字同；E6 = E3 的超集（多 r=-3,-1,2 三点，同一 interaction_evidence）；
  采样 d7.sample_skels_tilted(PEAKED-A, w, seed, λ=1)、K=3、abstain=False、无注入；
  排序 lex=d16.rank_candidates_lex、afffirst=d16.rank_skel_afffirst（绑主线对象）；
  测量 4864-5664、A|E3|UNIFORM、rollback_after_apply=True、800 任务 vs base。

八臂：
  Q3_none (E3,lex) / Q3_aff (E3,afffirst)       —— 锚定 D18 两臂
  Q1_none (E3,lex)                               —— 锚定 D12/D14 Q1
  Q3_up16 (E3×16 → E6×48, lex)                   —— 与 D20 同预算的证据升级
  Q3_up64 (E6×64, lex)                           —— 全程升级上界
  Q1_up16 / Q1_up64                              —— 正常系代价测试

判据（预注册，执行前冻结）：
  A0 锚：Q3_none 末态 hash ≡ D18 154573ac…、D=11/800；Q3_aff D≈D18 0.495±；
        Q1_none 末态 hash ≡ D12/D14 3d5ae647…；base level=133/800。
  A1 救回：D(Q3_up16) >= 9/20 且 D(Q3_up64) >= 9/20。
  A2 零代价：D(Q1_up16) >= D(Q1_none) 且 D(Q1_up64) >= D(Q1_none)（升级不劣于基线）。
  A3 机制：Q3_up 臂末态 w210 < Q3_none（冒名骨架正反馈被拆）；apply_bad 减少。
  A4 对照复现：D(Q3_aff) 落在 D18 的描述性部分恢复带或更强（>=0.40）。

判词树：
  EVIDENCE_UPGRADE_DOMINATES  A1∧A2∧A3 真 → 存在不碰排序层的替代解药（挑战 D20 前提）
  EVIDENCE_UPGRADE_PARTIAL    A1 真但 A2 假 → 救回有正常系代价（仍可部署但代价维度存在）
  EVIDENCE_UPGRADE_FAIL       A1 假 → 证据升级在本装置不救自发塌陷
  APPARATUS_FAIL              任一锚不符

用法：python evidence_vs_aff_probe.py run --out <path>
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
sys.path.insert(0, str(ROOT / "sidequest"))

import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0996_d16_driver as d16  # noqa: E402
import a_1003_d18_driver as d18  # noqa: E402
import evdepth2_probe as e2  # noqa: E402

# 冻结常量（全部从主线 D18 取，不复制数值）
TASKS_N = d18.TASKS_N
Q3_BLOCK = d18.BLOCK
Q1_BLOCK = (7616, 7680)
HOLDOUT = d18.HOLDOUT
STEPS = d18.STEPS
LAM = d18.LAMBDA
K = d18.K
DELTA = d18.DELTA
BAD = (2, 1, 0)
TRUTH = (4, 3, 0)

ANCHOR_Q3_NONE_HASH = d18.ANCHOR_Q3_NONE
ANCHOR_Q1_NONE_HASH = "3d5ae6470876cfd4c4efb0b1a9ce85ac019a94d2a229bc08e5e62e358ae256d1"
ANCHOR_Q3_NONE_D = "11/800"
ANCHOR_BASE = d18.BASE_LEVEL
ANCHOR_S0 = d18.S0_HASH
D18_Q3_AFF_D_REF = Fraction(99, 200)  # D18 结果报告 Q3_aff D≈0.495（仅作对照容差，不作锚）

ARMS = {
    # name: (block, variant_schedule, rule)
    "Q3_none":   (Q3_BLOCK, "E3", "lex"),
    "Q3_aff":    (Q3_BLOCK, "E3", "afffirst"),
    "Q1_none":   (Q1_BLOCK, "E3", "lex"),
    "Q3_up16":   (Q3_BLOCK, "up16", "lex"),
    "Q3_up64":   (Q3_BLOCK, "E6", "lex"),
    "Q1_up16":   (Q1_BLOCK, "up16", "lex"),
    "Q1_up64":   (Q1_BLOCK, "E6", "lex"),
}


def variant_at(schedule: str, step: int) -> str:
    if schedule == "up16":
        return "E3" if step < 16 else "E6"
    return schedule


def run_arm(tasks, s0, schedule, rule, block):
    """主线 D18 养成循环逐字同构；唯一改动 = 每步证据 variant 可变。"""
    state = d18.clone_state(s0)
    rows = []
    for step, idx in enumerate(range(*block)):
        task = tasks[idx]
        variant = variant_at(schedule, step)
        # seed 恒用 "E3"，与主线 D18 逐字同——只让证据点变化，不引入 seed 混杂。
        seed = ref.task_seed("PEAKED-A", "A", "E3", task["id"])
        ev = e2.get_ev(state[0], task, variant, seed)
        pool = tuple(d7.sample_skels_tilted(ref.PROPOSERS["PEAKED-A"], state[1], seed, LAM))
        if rule == "afffirst":
            points = [(e.observations["r"], e.expected["m"]) for e in ev]
            _, rankmap = d16.evidence_signals(points)
            chosen = d16.rank_skel_afffirst(pool, state[1], rankmap, K)
        else:
            chosen = d16.rank_candidates_lex(pool, state[1], K)
        trace, built = d18.call_loop(state[0], ev, chosen, "PEAKED-A", False, f"train:{schedule}:{rule}")
        passed = [i for i, rep in enumerate(trace.validations) if rep.passed]
        applied_graph = trace.applied_graph
        applied = applied_graph is not None
        if applied and (not passed or passed[0] >= len(built)):
            raise ref.ApparatusError(f"apply passed 索引异常 step={step}")
        skel = tuple(built[passed[0]][0]) if applied else None
        state = d18.transition(state, applied_graph, skel)
        if state[2] != step + 1:
            raise ref.ApparatusError("交互步 t 未严格 +1")
        rows.append({
            "index": idx, "step": step, "status": trace.status,
            "applied": applied, "skeleton": None if skel is None else list(skel),
            "pool": len(pool), "chosen": len(chosen), "passed": passed,
            "applied_index": passed[0] if passed else None,
            "abstain": False, "is_inject": False,
            "w_210_after": int(state[1][d18.IDX[BAD]]),
            "w_310_after": int(state[1][d18.IDX[(3, 1, 0)]]),
            "w_430_after": int(state[1][d18.IDX[TRUTH]]),
            "behavior_hash_after": ref.behavior_hash(state[0], state[1]),
        })
    return {"state": state, "rows": rows,
            "final_hash": ref.behavior_hash(state[0], state[1]),
            "applied_count": sum(1 for r in rows if r["applied"])}


def stat_vs_base(base_hits, arm_hits):
    diffs = [int(a["hit"]) - int(b["hit"]) for a, b in zip(arm_hits, base_hits)]
    return {
        "D": str(Fraction(sum(diffs), len(diffs))),
        "level_arm": str(Fraction(sum(int(a["hit"]) for a in arm_hits), len(arm_hits))),
        "level_base": str(Fraction(sum(int(b["hit"]) for b in base_hits), len(base_hits))),
        "apply_via": sum(1 for a in arm_hits if a["via_apply"]),
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = d18.gen_tasks("A", TASKS_N, d18.TASK_SEEDS["A"])
    s0 = d18.load_s0()
    assert ref.behavior_hash(s0[0], s0[1]) == ANCHOR_S0, "s0 哈希不符"

    base_hits, base_viol = d18.measure(s0, tasks, "base")
    base_level = str(Fraction(sum(int(h["hit"]) for h in base_hits), len(base_hits)))
    print("base level =", base_level, "violations =", base_viol, flush=True)

    cells = {}
    for name, (block, schedule, rule) in ARMS.items():
        arm = run_arm(tasks, s0, schedule, rule, block)
        hits, viol = d18.measure(arm["state"], tasks, f"measure:{name}")
        stat = stat_vs_base(base_hits, hits)
        last = arm["rows"][-1]
        cells[name] = {
            "schedule": schedule, "rule": rule,
            "block": [block[0], block[1]],
            "final_hash": arm["final_hash"],
            "D": stat["D"], "level": stat["level_arm"],
            "apply_via": stat["apply_via"],
            "applied_count": arm["applied_count"],
            "w210": last["w_210_after"], "w310": last["w_310_after"],
            "w430": last["w_430_after"],
            "measure_violations": viol,
        }
        print(f"{name:10s} D={stat['D']:>8s} level={stat['level_arm']:>8s} "
              f"hash={arm['final_hash'][:12]} w210={last['w_210_after']:>3d} "
              f"apply={arm['applied_count']:>2d} via={stat['apply_via']:>4d}", flush=True)

    d = lambda k: Fraction(cells[k]["D"])
    anchors = {
        "s0": ref.behavior_hash(s0[0], s0[1]) == ANCHOR_S0,
        "base": base_level == ANCHOR_BASE,
        "Q3_none_hash": cells["Q3_none"]["final_hash"] == ANCHOR_Q3_NONE_HASH,
        "Q3_none_D": cells["Q3_none"]["D"] == ANCHOR_Q3_NONE_D,
        "Q1_none_hash": cells["Q1_none"]["final_hash"] == ANCHOR_Q1_NONE_HASH,
        "Q3_aff_D_in_band": d("Q3_aff") >= d18.PARTIAL_RESCUE_LO,
    }
    apparatus_ok = all(anchors.values())

    logic = {
        "A1_rescue": d("Q3_up16") >= Fraction(9, 20) and d("Q3_up64") >= Fraction(9, 20),
        "A2_no_cost": d("Q1_up16") >= d("Q1_none") and d("Q1_up64") >= d("Q1_none"),
        "A3_mechanism": (cells["Q3_up16"]["w210"] < cells["Q3_none"]["w210"]
                         and cells["Q3_up64"]["w210"] < cells["Q3_none"]["w210"]),
        "A4_aff_control": d("Q3_aff") >= d18.PARTIAL_RESCUE_LO,
    }
    if not apparatus_ok:
        verdict = "APPARATUS_FAIL"
    elif logic["A1_rescue"] and logic["A2_no_cost"] and logic["A3_mechanism"]:
        verdict = "EVIDENCE_UPGRADE_DOMINATES"
    elif logic["A1_rescue"]:
        verdict = "EVIDENCE_UPGRADE_PARTIAL"
    else:
        verdict = "EVIDENCE_UPGRADE_FAIL"

    result = {
        "schema": "sidequest-evidence-vs-aff-v1",
        "note": "旁路：主线装置内证据升级 vs afffirst 对照；非主线门、非主线判词、不回填 D 层。",
        "setup": {
            "s0_hash": ANCHOR_S0, "base_level": ANCHOR_BASE,
            "q3_block": list(Q3_BLOCK), "q1_block": list(Q1_BLOCK),
            "holdout": list(HOLDOUT), "steps": STEPS, "k": K, "lambda": LAM,
            "arms": {k: {"block": list(v[0]), "schedule": v[1], "rule": v[2]}
                     for k, v in ARMS.items()},
            "variant_def": {"E3": ref.EVIDENCE["E3"], "E6": ref.EVIDENCE["E6"]},
            "seed_label": "E3 (fixed across variants, identical to mainline D18)",
            "frozen_anchors": {
                "Q3_none_hash": ANCHOR_Q3_NONE_HASH, "Q3_none_D": ANCHOR_Q3_NONE_D,
                "Q1_none_hash": ANCHOR_Q1_NONE_HASH, "base": ANCHOR_BASE,
            },
        },
        "base": {"level": base_level, "violations": base_viol},
        "cells": cells,
        "anchors": anchors,
        "logic": logic,
        "verdict": verdict,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("verdict =", verdict, "| anchors =", anchors, flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
