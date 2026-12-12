"""旁路研究（不影响主线）：跨世界归零的机制分解——2×3 受控判别。

问题：D 层已知「跨世界归零」（D3b 0.0125 / D7 cross 0.040 / D8 类级未测），
但从未有机制解释「为什么」。本驱动只读复用主线 driver 对象，不改 src/、
不写 results/ 正式区、不占 docs 编号、不碰 round.lock/auto-state。

判别设计（固定养成后的图 G，只变 w 身份，隔离「经验身份」因素）：
  因子1 出题器 ∈ {PEAKED-A(peak 世界A真骨架 (4,3,0)), UNIFORM}
  因子2 w 状态 ∈ {base(w=0), A-native(世界A养成所得 w),
                 B-aligned(把 A-native 中 (4,3,0) 的计数平移到世界B真骨架 (3,2,0))}
  测量：世界B留出块 (800,1600)，真骨架 (3,2,0)。

两个待证机制：
  M1 出题器采样错配：PEAKED-A 把 0.9 压在 (4,3,0)，世界B真骨架 (3,2,0) 进不了候选池。
     => P(池含 (3,2,0))：PEAKED-A ≈ 0.014 << UNIFORM ≈ 0.13
  M2 经验身份错配：即便 (3,2,0) 入池，w 偏向 (4,3,0) 的排序键会把它压后。
     => UNIFORM 下 D(B-aligned) 显著 > D(A-native)

用法：python cross_world_probe.py run --out <path>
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

TRUTH_A = (4, 3, 0)
TRUTH_B = (3, 2, 0)
PROBES = ("base", "A-native", "B-aligned")
PROPOSERS = ("PEAKED-A", "UNIFORM")
HOLDOUT_B = d7.D7_B_HOLDOUT
BLOCK = d7.D7_BLOCK
EVNAME = "E3"
LAM = d7.LAMBDA
K = d7.D7_K


def _mean(xs):
    return Fraction(sum(xs), len(xs)) if xs else Fraction(0)


def shift_identity(w, src=TRUTH_A, dst=TRUTH_B):
    """把 w 中 src 骨架的全部计数平移到 dst（总量不变，纯身份替换）。"""
    out = list(w)
    c = out[ref._index(src)]
    out[ref._index(src)] = 0
    out[ref._index(dst)] = out[ref._index(dst)] + c
    return tuple(out)


def measure(graph, w, tasks, indices, proposer, lam=LAM, truth=TRUTH_B):
    """固定 graph、给定 w 的留出测量；深拷贝+rollback 不反馈，断言行为哈希不变。"""
    hits = []
    state = (graph, w, 0)
    for idx in indices:
        task = tasks[idx]
        seed = ref.task_seed(proposer, task["world"], EVNAME, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, EVNAME, "adaptive", seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS[proposer], w, seed, lam)
        chosen = ref.rank_candidates(pool, w, K)
        snap = ref.holdout_snapshot(state)
        trace, _ = ref._call_loop(snap["state"][0], ev, chosen, proposer, True, d7.D7_ABSTAIN)
        if ref.behavior_hash(snap["state"][0], snap["state"][1]) != snap["behavior_hash_before"]:
            raise d7.ApparatusError("留出测量改变了状态：不反馈断言失败")
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        pool_has = int(truth in [tuple(S) for S in pool])
        chosen_has = int(truth in [tuple(S) for S in chosen])
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        hits.append({
            "task": task["id"],
            "hit": ref.quality_of(desc, task["truths"]),
            "pool_has_truth": pool_has,
            "chosen_has_truth": chosen_has,
            "applied_index": wins[0] if wins else None,
        })
    return hits


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks_a, tasks_b = d7._tasks()
    s0 = (tasks_a[BLOCK[0]]["wrong"], ref.empty_w(), 0)
    # 养成阶段：世界A、PEAKED-A、16 步，得真实 w_A 与养成后图 G_T
    state_A, ledger = d7.run_steps(tasks_a, range(*BLOCK), "A", EVNAME, "PEAKED-A", s0, lam=LAM)
    g_T, w_A = state_A[0], state_A[1]
    w_align = shift_identity(w_A)

    c_a = w_A[ref._index(TRUTH_A)]
    c_b = w_A[ref._index(TRUTH_B)]
    c_align_a = w_align[ref._index(TRUTH_A)]
    c_align_b = w_align[ref._index(TRUTH_B)]
    if c_a <= 0:
        raise d7.ApparatusError(f"养成未使世界A真骨架计数为正：w_A[{TRUTH_A}]={c_a}，判别失效")

    ws = {"base": ref.empty_w(), "A-native": w_A, "B-aligned": w_align}
    indices = range(*HOLDOUT_B)
    cells = {}
    for prop in PROPOSERS:
        for name in PROBES:
            hits = measure(g_T, ws[name], tasks_b, indices, prop)
            cells[f"{prop}|{name}"] = {
                "level": str(_mean([h["hit"] for h in hits])),
                "pool_has_truth": str(_mean([h["pool_has_truth"] for h in hits])),
                "chosen_has_truth": str(_mean([h["chosen_has_truth"] for h in hits])),
                "n": len(hits),
            }

    # D = arm − base（同出题器、同图，只差 w 身份）
    deltas = {}
    for prop in PROPOSERS:
        for name in ("A-native", "B-aligned"):
            a = cells[f"{prop}|{name}"]
            b = cells[f"{prop}|base"]
            diffs = []
            # 重算逐任务差（measure 未落盘逐项，此处按 level 差给出点估计；CI 另由 verify 精确重算）
            deltas[f"{prop}|{name}"] = {
                "D_point": str(Fraction(a["level"]) - Fraction(b["level"])),
            }

    result = {
        "schema": "sidequest-cross-world-probe-v1",
        "note": "旁路探索，非主线判词；不升级/降级任何 D 门；不改 src/results/docs/状态/锁。",
        "setup": {
            "truth_A": list(TRUTH_A), "truth_B": list(TRUTH_B),
            "holdout_B": list(HOLDOUT_B), "evname": EVNAME,
            "lambda": LAM, "K": K, "proposers": list(PROPOSERS), "w_probes": list(PROBES),
            "graph": "养成后 G_T，全部探针固定同一张图，只变 w 身份",
            "tasks_b_n": len(tasks_b),
        },
        "w_audit": {
            "w_A_at_truth_A": c_a, "w_A_at_truth_B": c_b,
            "w_align_at_truth_A": c_align_a, "w_align_at_truth_B": c_align_b,
            "identity_shift_conserves_total": (c_a + c_b) == (c_align_a + c_align_b),
            "ledger_len": len(ledger),
        },
        "cells": cells,
        "deltas": deltas,
        "verdict_logic": {
            "M1_samples_mismatch": (
                Fraction(cells["PEAKED-A|base"]["pool_has_truth"])
                < Fraction(cells["UNIFORM|base"]["pool_has_truth"])
            ),
            "M2_identity_mismatch": (
                Fraction(deltas["UNIFORM|B-aligned"]["D_point"])
                > Fraction(deltas["UNIFORM|A-native"]["D_point"])
            ),
        },
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "event": "SIDEQUEST_PROBE_WRITTEN", "out": args.out,
        "w_A_at_A": c_a, "w_A_at_B": c_b,
        "M1": result["verdict_logic"]["M1_samples_mismatch"],
        "M2": result["verdict_logic"]["M2_identity_mismatch"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
