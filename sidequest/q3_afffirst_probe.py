"""旁路第十二题：afffirst 能否也解 D12 Q3 接管——统一解药覆盖主线全部已知接管模式？

第十一题证明 afffirst（证据亲和主导 w）通吃 D13 R2 注入接管（同类 94.8%/异类 89.5%）。
主线已知接管场景还剩最后一个：D12 Q3 块 7744-7808 的自发接管（无注入窗，
λ=1 倾斜采样下 (2,1,0) 靠字典序 tie-break 在 w 持平早期抢到 apply 后正反馈锁定，
D12 冻结 applied 58/64、(2,1,0) 40 次，留出 9/50=0.180）。

本题在 Q3 场景加两臂（其余五臂复用已验证的 q3_mitigation_probe 原代码作交叉锚点）：
  skel-afffirst  骨架级 w，rank=(证据亲和位次, -w, S) —— 统一解药
  skel-aff       骨架级 w，rank=(-w, 亲和位次, S) —— 平手 tie-break 负对照
                  （第十题证明 w 领先时第二键失效，Q3 全程 64 步养成预期同样失效）

若 skel-afffirst 在 Q3 也救回且不劣于 class-evg（阶段六最好 517/800），
则统一解药覆盖主线全部三种已知接管模式（D13 R2 同类/异类、D12 Q3 自发），
Z-1 第四候选的实证链闭合。

判据（描述性，非主线门）：
  Q0 交叉锚点：skel-D12 level==9/50 & apply_bad==40；oracle==563/800（与阶段六逐字一致）
  Q1 afffirst 救回：skel-afffirst > skel-D12 且 apply_bad 显著下降
  Q2 不劣于旧最优：skel-afffirst >= class-evg
  Q3 负对照不越位：skel-aff <= skel-afffirst
  Q4 不越上界：所有臂 <= skel-Baligned

用法：python q3_afffirst_probe.py run --out <path>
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
import a_0872_driver as r  # noqa: E402
import a_0984_d12_driver as d12  # noqa: E402
import q3_mitigation_probe as q3  # noqa: E402

TRUTH_A = q3.TRUTH_A
BAD = q3.BAD
LAM = q3.LAM
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
ANCHOR_ARMS = ("skel-D12", "class-lex", "class-mdl", "class-evg", "skel-Baligned")
NEW_ARMS = ("skel-afffirst", "skel-aff")
ARMS = ANCHOR_ARMS + NEW_ARMS
# 阶段六冻结锚点（q3_mitigation_s100_run1/run2 逐字节一致）
ANCHOR_LEVELS = {"skel-D12": "9/50", "class-lex": "143/800", "class-mdl": "1/2",
                 "class-evg": "517/800", "skel-Baligned": "563/800"}


def evidence_signals(points):
    sig = {}
    for S in r.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    rankmap = {S: i for i, S in enumerate(order)}
    return sig, rankmap


def rank_by_rule(pool, w, rule, rankmap):
    def key(raw):
        S = tuple(raw)
        if rule == "skel-afffirst":   # 证据亲和主导 w
            return (rankmap[S], -w[ref._index(S)], S)
        if rule == "skel-aff":        # w 主导，平手按亲和（负对照）
            return (-w[ref._index(S)], rankmap[S], S)
        raise ValueError(rule)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d7.D7_K])


def train_aff(arm, tasks, s0):
    """Q3 全程 64 步骨架级养成，排序键换成 afffirst/aff。"""
    apply_skel = []
    state = s0
    for idx in q3.Q3:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], q3.EVNAME, task["id"])
        ev, _ = ref.interaction_evidence(state[0], task, q3.EVNAME, "adaptive", seed)
        points = [(e.observations["r"], e.expected["m"]) for e in ev]
        _, rankmap = evidence_signals(points)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
        chosen = rank_by_rule(pool, state[1], arm, rankmap)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d7.D7_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
        if skel is not None:
            apply_skel.append(skel)
    return state, apply_skel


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
        if arm in ANCHOR_ARMS:
            state, apply_skel = q3.train_arm(arm, tasks, s0)
            m = q3.measure_arm(arm, state, tasks)
        else:
            state, apply_skel = train_aff(arm, tasks, s0)
            m = q3.measure_arm("skel-D12", state, tasks)  # skel 口径测量
            m["state_hash"] = ref.behavior_hash(state[0], state[1])
        cnt = Counter(apply_skel)
        m["apply_n"] = len(apply_skel)
        m["apply_bad"] = cnt[BAD]
        m["apply_true"] = cnt[TRUTH_A]
        m["apply_top"] = [[list(S), c] for S, c in cnt.most_common(6)]
        cells[arm] = m
        print(arm, "level=", m["level"], "apply_bad=", cnt[BAD],
              "apply_true=", cnt[TRUTH_A], flush=True)

    lv = lambda a: Fraction(cells[a]["level"])
    logic = {
        "Q0_anchor_d12": cells["skel-D12"]["level"] == ANCHOR_LEVELS["skel-D12"]
                          and cells["skel-D12"]["apply_bad"] == 40,
        "Q0_anchor_oracle": cells["skel-Baligned"]["level"] == ANCHOR_LEVELS["skel-Baligned"],
        "Q0_anchor_all": all(cells[a]["level"] == ANCHOR_LEVELS[a] for a in ANCHOR_ARMS),
        "Q1_afffirst_rescues": lv("skel-afffirst") > lv("skel-D12")
                                and cells["skel-afffirst"]["apply_bad"] < cells["skel-D12"]["apply_bad"],
        "Q2_beats_prev_best": lv("skel-afffirst") >= lv("class-evg"),
        "Q3_negctrl_no_better": lv("skel-aff") <= lv("skel-afffirst"),
        "Q4_no_exceed_oracle": all(lv(a) <= lv("skel-Baligned") for a in ARMS
                                   if a != "skel-Baligned"),
    }
    result = {
        "schema": "sidequest-q3-afffirst-v1",
        "note": "旁路：统一解药覆盖 Q3 自发接管；非主线判词，不占编号/锁。",
        "setup": {
            "s0_hash": d12.D12_HASH_S0, "q3_block": [7744, 7808],
            "holdout": [4864, 5664], "readout": "A|E3|UNIFORM", "lambda": LAM,
            "K": d7.D7_K, "abstain": d7.D7_ABSTAIN,
            "arms": list(ARMS), "anchor_levels": ANCHOR_LEVELS,
            "anchor_source": "sidequest/results/q3_mitigation_s100_run1.json（双跑逐字节一致）",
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
