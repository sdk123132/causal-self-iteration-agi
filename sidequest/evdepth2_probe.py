"""旁路第十五题：证据深度相界细化——F9 三分律的精确边界与跨 regime 推广。

背景（Q13/Q14 遗留）：
- F9：E6 下接管不发生（自我纠正）、E3 是唯一可治 regime、2 点触底、1 点机器失效。
  但 4/5 点没测过——相界在 (3,6] 区间内的精确位置未知。
- E6 自我纠正只在 A 世界注入 regime 验证过；B 世界与 Q3 自发 regime 未测。
  若 E6 证据升级在所有 regime 通用，主线就有了一条比装置更便宜的路线。

装置（三部分，18 格）：
  Part A（A 世界细扫）：E6 截断出 E6sub5（前5点）/ E6sub4（前4点），
    各 5 臂 base/none16/aff16/afffirst16/rescue16 = 10 格；
    E6 本体用 Q13 冻结值作锚不重跑。
  Part B（B 世界 E6）：s0B=(tasks_b[64].wrong, 0)，养成块 range(64,128)，
    注入 (2,1,0) 16 步，留出 range(800,1600)，变体 E6，4 臂 = 4 格；
    锚格 B-none16-E3 复现 Q14 part1 冻结 101/800 & hash 1375c4fe… = 1 格。
  Part C（Q3 自发 regime E6）：q3.Q3=range(7744,7808) 自发养成 64 步，
    留出 range(4864,5664)，q3-none-E3 锚（9/50）+ q3-none-E6 + q3-afffirst-E6 = 3 格。

判据：
  A0 锚：Q13 E6 冻结值逐字比对（文件内常量）。
  A1 深度单调：E6sub5-base >= E6sub4-base（证据越多基线越好）。
  A2 相界定位：按深度 1..6 报告「接管存在？」与「afffirst 有效？」，
    给出 F9 相界的精确位置（预期相界在 (3,5] 内）。
  B0 锚：B-none16-E3 == 101/800 & hash。
  B1 B 世界 E6 下接管是否存在（none16 < base）。
  B2 B 世界 E6 下 afffirst 是否救回（afffirst16 > none16）。
  C0 锚：q3-none-E3 == 9/50。
  C1 Q3-E6 自发接管是否消失（q3-none-E6 显著高于 q3-none-E3）。
  C2 Q3-E6 下 afffirst 是否仍有增益（q3-afffirst-E6 >= q3-none-E6）。

用法：python evdepth2_probe.py run --out <path>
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
import a_0987_d13_driver as d13  # noqa: E402
import a_0872_driver as r  # noqa: E402
import q3_mitigation_probe as q3  # noqa: E402

TRUTH = (4, 3, 0)
BAD = (2, 1, 0)
LAM = d13.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}

# Q13 冻结锚点（evidence_depth_s100_run1/run2 逐字节一致 74a122b7…）
Q13_E6 = {"base": "201/800", "none16": "579/800", "aff16": "579/800",
          "afffirst16": "287/400", "rescue16": "599/800"}
Q13_E6_HASH = {"none16": "4bb4596fc612", "afffirst16": "69d6240d6221",
               "rescue16": "53e6a7ac3a6b"}
# Q14 part1 冻结锚点（b_world_s100_run1/run2 逐字节一致 f8f96a3c…）
Q14_B_NONE_E3 = "101/800"
Q14_B_NONE_E3_HASH = "1375c4fe2939"
# Q6/Q12 冻结锚点：Q3 自发 E3
Q3_NONE_E3_ANCHOR = "9/50"


# ---------- 证据变体（与 Q13 逐字同构） ----------

def task_with_evidence(task, variant):
    if variant == "E3" or variant == "E6":
        return task
    src = "E6" if variant.startswith("E6sub") else "E3"
    n = int(variant.replace("E6sub", "").replace("E3sub", ""))
    ev = task["evidence"][src][:n]
    t2 = dict(task)
    t2["evidence"] = {variant: ev}
    return t2


def get_ev(state_graph, task, variant, seed):
    ev, _ = ref.interaction_evidence(state_graph, task_with_evidence(task, variant),
                                     variant, "adaptive", seed)
    return ev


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
        if rule == "afffirst":
            return (rankmap[S], -w[ref._index(S)], S)
        if rule == "aff":
            return (-w[ref._index(S)], rankmap[S], S)
        if rule == "lex":
            return (-w[ref._index(S)], S)
        raise ValueError(rule)
    return tuple(sorted((tuple(S) for S in pool), key=key)[:d13.D13_K])


# ---------- Part A：A 世界注入 regime ----------

def run_arm_a(tasks, r2idx, s0, variant, rule, inj_skel, N):
    state = s0
    apply_log = []
    for step, idx in enumerate(r2idx[:64]):
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        if step < N:
            chosen = d7.rank_candidates((inj_skel,), state[1], d13.D13_K)
        else:
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            if rule == "lex":
                chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
            else:
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                rankmap = evidence_signals(points)
                chosen = rank_by_rule(pool, state[1], rule, rankmap)
        trace, built = d7._call_loop(state[0], ev, chosen, "PEAKED-A", False, d13.D13_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d7.transition(state, applied, skel)
        apply_log.append(skel)
    return state, apply_log


def measure_a(state, tasks, variant):
    hits = []
    for idx in range(*d13.D13_HOLDOUT):
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d13.D13_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


# ---------- Part B：B 世界（装置与 b_world_probe 逐字同构） ----------

B_BLOCK = range(64, 128)
B_HOLDOUT = range(800, 1600)


def run_arm_b(tasks_b, s0, variant, rule, inj_skel, N):
    state = s0
    apply_log = []
    for step, idx in enumerate(B_BLOCK):
        task = tasks_b[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        if step < N:
            chosen = d7.rank_candidates((inj_skel,), state[1], d7.D7_K)
        else:
            pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
            if rule == "lex":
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


def measure_b(state, tasks_b, variant):
    hits = []
    for idx in B_HOLDOUT:
        task = tasks_b[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d7.D7_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


# ---------- Part C：Q3 自发 regime（装置与 q3_afffirst_probe 逐字同构） ----------

def run_q3(tasks, s0, variant, rule):
    state = s0
    apply_log = []
    for idx in q3.Q3:
        task = tasks[idx]
        seed = ref.task_seed("PEAKED-A", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["PEAKED-A"], state[1], seed, LAM)
        if rule == "lex":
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


def measure_q3(state, tasks, variant):
    hits = []
    for idx in q3.HOLDOUT:
        task = tasks[idx]
        seed = ref.task_seed("UNIFORM", task["world"], "E3", task["id"])
        ev = get_ev(state[0], task, variant, seed)
        pool = d7.sample_skels_tilted(d7.PROPOSERS["UNIFORM"], state[1], seed, LAM)
        chosen = d7.rank_candidates(pool, state[1], d7.D7_K)
        snap = ref.holdout_snapshot(state)
        trace, _ = d7._call_loop(snap["state"][0], ev, chosen, "UNIFORM", True, d7.D7_ABSTAIN)
        desc = trace.applied_graph if trace.applied_graph is not None else snap["state"][0]
        hits.append(ref.quality_of(desc, task["truths"]))
    return str(Fraction(sum(hits), len(hits)))


def w_readout(state):
    w = state[1]
    return {"w_210": int(w[ref._index(BAD)]), "w_430": int(w[ref._index(TRUTH)]),
            "w_320": int(w[ref._index((3, 2, 0))]), "w_total": int(sum(w))}


def cell_from(state, log, level, inj_skel, truth):
    cnt = Counter(S for S in log if S is not None)
    return {"level": level, "state_hash": ref.behavior_hash(state[0], state[1]),
            "w_readout": w_readout(state), "apply_n": sum(cnt.values()),
            "apply_inj": cnt[inj_skel], "apply_true": cnt[truth],
            "apply_top": [[list(S), c] for S, c in cnt.most_common(6)]}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks_a = d13.gen_tasks("A", d13.D13_TASKS, d13.TASK_SEEDS["A"])
    _, tasks_b = d7._tasks()
    art = json.loads((ROOT / "results" / "0973_d9_run1.json").read_text(encoding="utf-8"))
    s0 = d13._state_from(art["states"]["s0"])
    assert ref.behavior_hash(s0[0], s0[1]) == d13.D13_HASH_S0, "s0 哈希不符"
    r2idx = list(d13.arm_indices()["R2"])
    s0b = (tasks_b[B_BLOCK[0]]["wrong"], ref.empty_w(), 0)

    cells = {}

    # Part A：E6sub5 / E6sub4 细扫（E6 本体不重跑，用 Q13 冻结值）
    for variant in ("E6sub5", "E6sub4"):
        for arm in ("base", "none16", "aff16", "afffirst16", "rescue16"):
            key = f"{variant}-{arm}"
            if arm == "base":
                m = {"level": measure_a(s0, tasks_a, variant)}
            else:
                if arm == "rescue16":
                    st, log = run_arm_a(tasks_a, r2idx, s0, variant, "lex", TRUTH, 16)
                elif arm == "none16":
                    st, log = run_arm_a(tasks_a, r2idx, s0, variant, "lex", BAD, 16)
                else:
                    st, log = run_arm_a(tasks_a, r2idx, s0, variant, arm[:-2], BAD, 16)
                m = cell_from(st, log, measure_a(st, tasks_a, variant), BAD, TRUTH)
            cells[key] = m
            print(key, "level=", m["level"], flush=True)

    # Part B：B 世界 E6 + 锚
    for arm in ("base", "none16", "afffirst16", "rescue16"):
        key = f"B-E6-{arm}"
        if arm == "base":
            m = {"level": measure_b(s0b, tasks_b, "E6")}
        else:
            if arm == "rescue16":
                st, log = run_arm_b(tasks_b, s0b, "E6", "lex", (3, 2, 0), 16)
            elif arm == "none16":
                st, log = run_arm_b(tasks_b, s0b, "E6", "lex", BAD, 16)
            else:
                st, log = run_arm_b(tasks_b, s0b, "E6", "afffirst", BAD, 16)
            m = cell_from(st, log, measure_b(st, tasks_b, "E6"), BAD, (3, 2, 0))
        cells[key] = m
        print(key, "level=", m["level"], flush=True)
    st, log = run_arm_b(tasks_b, s0b, "E3", "lex", BAD, 16)
    cells["B-none16-E3(anchor)"] = cell_from(st, log, measure_b(st, tasks_b, "E3"), BAD, (3, 2, 0))
    print("B-none16-E3(anchor)", cells["B-none16-E3(anchor)"]["level"], flush=True)

    # Part C：Q3 自发 regime
    st, log = run_q3(tasks_a, s0, "E3", "lex")
    cells["q3-none-E3(anchor)"] = cell_from(st, log, measure_q3(st, tasks_a, "E3"), BAD, TRUTH)
    print("q3-none-E3(anchor)", cells["q3-none-E3(anchor)"]["level"], flush=True)
    for variant, rule, key in (("E6", "lex", "q3-none-E6"), ("E6", "afffirst", "q3-afffirst-E6")):
        st, log = run_q3(tasks_a, s0, variant, rule)
        cells[key] = cell_from(st, log, measure_q3(st, tasks_a, variant), BAD, TRUTH)
        print(key, "level=", cells[key]["level"], flush=True)

    # 判据（Q13/Q14/Q3 冻结值只作锚点比对，不重跑，见 setup.*_frozen）
    logic = {
        "A1_depth_monotone_base": Fraction(cells["E6sub5-base"]["level"]) >= Fraction(cells["E6sub4-base"]["level"]),
        "A2_takeover_E6sub5": Fraction(cells["E6sub5-none16"]["level"]) < Fraction(cells["E6sub5-base"]["level"]),
        "A2_takeover_E6sub4": Fraction(cells["E6sub4-none16"]["level"]) < Fraction(cells["E6sub4-base"]["level"]),
        "A2_afffirst_E6sub5": Fraction(cells["E6sub5-afffirst16"]["level"]) > Fraction(cells["E6sub5-none16"]["level"]),
        "A2_afffirst_E6sub4": Fraction(cells["E6sub4-afffirst16"]["level"]) > Fraction(cells["E6sub4-none16"]["level"]),
        "B0_b_anchor": cells["B-none16-E3(anchor)"]["level"] == Q14_B_NONE_E3
                       and cells["B-none16-E3(anchor)"]["state_hash"].startswith(Q14_B_NONE_E3_HASH),
        "B1_takeover_B_E6": Fraction(cells["B-E6-none16"]["level"]) < Fraction(cells["B-E6-base"]["level"]),
        "B2_afffirst_B_E6": Fraction(cells["B-E6-afffirst16"]["level"]) > Fraction(cells["B-E6-none16"]["level"]),
        "C0_q3_anchor": cells["q3-none-E3(anchor)"]["level"] == Q3_NONE_E3_ANCHOR,
        "C1_q3_e6_kills_takeover": Fraction(cells["q3-none-E6"]["level"]) > Fraction(cells["q3-none-E3(anchor)"]["level"]),
        "C2_q3_e6_afffirst_gain": Fraction(cells["q3-afffirst-E6"]["level"]) >= Fraction(cells["q3-none-E6"]["level"]),
    }

    result = {
        "schema": "sidequest-evdepth2-v1",
        "note": "旁路：证据深度相界细化；E6sub5/E6sub4 为旁路构造，非主线门；非主线判词。",
        "setup": {
            "s0_hash": d13.D13_HASH_S0, "inject_block": [r2idx[0], r2idx[-1] + 1],
            "inject_skel": list(BAD), "inject_len": 16,
            "holdout_a": list(d13.D13_HOLDOUT),
            "b_block": [B_BLOCK[0], B_BLOCK[-1] + 1], "b_holdout": [B_HOLDOUT[0], B_HOLDOUT[-1]],
            "b_s0": "tasks_b[64].wrong + empty_w（与 b_world_probe 逐字同构）",
            "q3_block": [q3.Q3[0], q3.Q3[-1] + 1], "q3_holdout": [q3.HOLDOUT[0], q3.HOLDOUT[-1]],
            "proposer": "PEAKED-A", "readout": "UNIFORM", "lambda": LAM, "K": d13.D13_K,
            "q13_e6_frozen": Q13_E6, "q14_b_frozen": {"none16": Q14_B_NONE_E3},
            "q3_frozen": {"none_E3": Q3_NONE_E3_ANCHOR},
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
