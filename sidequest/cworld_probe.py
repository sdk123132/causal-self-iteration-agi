"""旁路第十九题：C 世界泛化——类级跨世界对齐是否依赖 A/B 同类巧合？

背景（Q9/remap 遗留）：
- D6/D8 的 legacy 类特征 f(S)=(len,1[0∈S],sum%2) 把 A 真骨架 (4,3,0)、B 真骨架
  (3,2,0)、坏骨架 (2,1,0) 全部归入同一类 (3,1,1)。remap_probe 冻结值显示
  类级 w_f 从 A 迁到 B 几乎追平 oracle（PEAKED-A 读数 251/800 vs 51/160），
  骨架级 w 只 189/800。此前所有"类级重映射"结论都建立在这个**同类巧合**上，
  从未在真骨架与 A 不同类的世界里测过。
- 本题构造 C 世界 = (4,2,0)，f=(3,1,0)（与 A/B/BAD 的 (3,1,1) 不同类），
  骨架在 ref.SK 内且保留常数项（避免 E3 的 r=0 点零信息造成地板效应；
  首轮误用无常数项 (4,2,1) 已作废，见报告 §披露）。问：类级通道还能跨世界
  对齐吗？排序层 afffirst 还能在这种异类接管场景下救回吗？

装置（与 B 世界逐字同构）：养成 C 任务 64–128、注入 16 步，留出 800–1600；
双载体：骨架级 w（D7）与类级 w_f（D8），留出读出统一用 UNIFORM 出题器。
  B|skel-inj-none(anchor)   B 世界 BAD 注入 + PEAKED-A + lex（冻结 101/800 & 1375c4fe…）
  B|class-A-native(anchor)  A 世界类级养成 → B 测量（冻结 251/800）
  C|skel-base              C 世界空 w 基线
  C|skel-A-native          A 骨架级养成 → C 测量（经验身份锁定）
  C|peakedC-base           C 出题器对齐养成 64 步（世界健康对照，排除地板效应）
  C|skel-inj-none          BAD 注入 + PEAKED-A + lex（塌陷是否存在）
  C|skel-inj-afffirst      BAD 注入 + PEAKED-A + afffirst（异类救回）
  C|skel-rescue            C 真骨架注入 + PEAKED-A + lex（上界）
  C|class-base             C 世界空 w_f 基线
  C|class-A-native         A 类级养成 → C 测量（关键反例候选）
  C|class-oracle           往 C 真类补 13 计数的 oracle（通道可达性）
  C|class-inj-none         BAD 注入 + PEAKED-A + 类级 lex（病是否随类走）

判据（预注册，描述性为辅）：
  L0 双锚逐字复现。
  L1 C 骨架级塌陷：inj-none < base。
  L2 C 骨架级 afffirst 救回：inj-afffirst > inj-none。
  L3 C 骨架级 afffirst 达到基线：inj-afffirst >= base。
  L4 同类巧合必要条件：C 类级 A-native 增益 < B 冻结类级 A-native 增益（251-157）/800。
  L5 类级通道可达：C class-oracle > C class-A-native 且 > C class-base。
  L6 不越上界：C skel-rescue >= C skel-inj-afffirst。
  L7 C 世界健康：C peakedC-base >= 31/160（B 世界健康基线）。

用法：python cworld_probe.py run --out <path>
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

import a_0872_driver as r  # noqa: E402
import a_0916_d1_driver as ref  # noqa: E402
import a_0967_d7_driver as d7  # noqa: E402
import a_0970_d8_driver as d8  # noqa: E402

BAD = (2, 1, 0)
TRUTH_A = (4, 3, 0)
TRUTH_B = (3, 2, 0)
TRUTH_C = (4, 2, 0)
LAM = d7.LAMBDA
BIG = 10 ** 9
TIER = {"unique": 0, "family": 1, "inconsistent": 2}
BLOCK = range(64, 128)          # B/C 世界养成-注入块（与 bworld3 逐字同构）
A_BLOCK = range(*d7.D7_BLOCK)   # A 世界原生养成块 6800–6816（remap 冻结口径）
HOLDOUT = range(800, 1600)
EVNAME = "E3"
C_SEED = 872003
C_NTASKS = 1600

# 冻结锚点（旁路第2/16题）
B_INJ_ANCHOR = ("101/800", "1375c4fe2939")
B_CLASS_ANCHOR = ("251/800",)
B_CLASS_BASE_FROZEN = Fraction(157, 800)
B_CLASS_GAIN_FROZEN = Fraction(251, 800) - B_CLASS_BASE_FROZEN


def make_peaked(peak):
    rest = [S for S in ref.SK if S != peak]
    p_rest = (Fraction(1) - Fraction(9, 10)) / len(rest)
    return {S: (Fraction(9, 10) if S == peak else p_rest) for S in ref.SK}


PROPOSER_C = make_peaked(TRUTH_C)


def evidence_signals(points):
    sig = {}
    for S in ref.SK:
        st, co = r.skeleton_status(points, S)
        l1 = sum(abs(c) for c in co) if co is not None else BIG
        sig[S] = (TIER[st], l1)
    order = sorted(sig, key=lambda X: (sig[X][0], sig[X][1], X))
    return {S: i for i, S in enumerate(order)}


def step_seed(task):
    # 与 bworld3 逐字同构：出题器名固定 "PEAKED-A"，world 来自任务自身
    return ref.task_seed("PEAKED-A", task["world"], EVNAME, task["id"])


def run_skel(tasks, proposer, rule, inj_skel, N):
    state = (tasks[BLOCK[0]]["wrong"], ref.empty_w(), 0)
    apply_log = []
    for step, idx in enumerate(BLOCK):
        task = tasks[idx]
        seed = step_seed(task)
        ev, _ = ref.interaction_evidence(state[0], task, EVNAME, "adaptive", seed)
        if step < N:
            chosen = ref.rank_candidates((inj_skel,), state[1], d7.D7_K)
        else:
            pool = d7.sample_skels_tilted(proposer, state[1], seed, LAM)
            if rule == "lex":
                chosen = ref.rank_candidates(pool, state[1], d7.D7_K)
            elif rule == "afffirst":
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                rankmap = evidence_signals(points)
                chosen = tuple(sorted(pool, key=lambda S: (rankmap[S],
                                                          -state[1][ref._index(S)], S))[:d7.D7_K])
            else:
                raise ValueError(rule)
        trace, built = ref._call_loop(state[0], ev, chosen, "PEAKED-A", False, d7.D7_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = ref.transition(state, applied, skel)
        apply_log.append(skel)
    return state, apply_log


def run_class(tasks, proposer, rule, inj_skel, N):
    state = (tasks[BLOCK[0]]["wrong"], d8.empty_wf(), 0)
    apply_log = []
    for step, idx in enumerate(BLOCK):
        task = tasks[idx]
        seed = step_seed(task)
        ev, _ = ref.interaction_evidence(state[0], task, EVNAME, "adaptive", seed)
        if step < N:
            chosen = d8.rank_f((inj_skel,), state[1], d8.D8_K)
        else:
            pool = d8.sample_skels_tilted_f(proposer, state[1], seed, LAM)
            if rule == "lex":
                chosen = d8.rank_f(pool, state[1], d8.D8_K)
            elif rule == "afffirst":
                points = [(e.observations["r"], e.expected["m"]) for e in ev]
                rankmap = evidence_signals(points)
                chosen = tuple(sorted(pool, key=lambda S: (
                    rankmap[S], -state[1][d8.FEATURES.index(d8._feat(S))], S))[:d8.D8_K])
            else:
                raise ValueError(rule)
        trace, built = ref._call_loop_f(state[0], ev, chosen, "PEAKED-A", False, d8.D8_ABSTAIN)
        applied = trace.applied_graph
        wins = [i for i, rep in enumerate(trace.validations) if rep.passed]
        skel = tuple(built[wins[0]][0]) if (applied is not None and wins) else None
        state = d8.transition_f(state, applied, skel)
        apply_log.append(skel)
    return state, apply_log


def measure_skel(state, tasks, proposer="UNIFORM"):
    hits = d7.measure_holdout(state, tasks, HOLDOUT, EVNAME, proposer, lam=LAM)
    return str(Fraction(sum(h["hit"] for h in hits), len(hits)))


def measure_class(state, tasks, proposer="UNIFORM"):
    hits = d8.measure_holdout_f(state, tasks, HOLDOUT, EVNAME, proposer, lam=LAM)
    return str(Fraction(sum(h["hit"] for h in hits), len(hits)))


def w_readout(state):
    w = state[1]
    return {"w_BAD": int(w[ref._index(BAD)]), "w_A": int(w[ref._index(TRUTH_A)]),
            "w_C": int(w[ref._index(TRUTH_C)]), "w_total": int(sum(w))}


def wf_readout(state):
    wf = state[1]
    return {"wf_BA_class": int(wf[d8.FEATURES.index(d8._feat(BAD))]),
            "wf_C_class": int(wf[d8.FEATURES.index(d8._feat(TRUTH_C))]),
            "wf_total": int(sum(wf))}


def skel_cell(tasks, state, apply_log, inj_skel, truth):
    cnt = Counter(S for S in apply_log if S is not None)
    return {
        "level": measure_skel(state, tasks),
        "state_hash": ref.behavior_hash(state[0], state[1]),
        "w_readout": w_readout(state),
        "apply_n": sum(cnt.values()),
        "apply_inj": cnt[inj_skel] if inj_skel else 0,
        "apply_true": cnt[truth] if truth else 0,
        "apply_top": [[list(S), c] for S, c in cnt.most_common(6)],
    }


def class_cell(tasks, state, apply_log, inj_skel, truth):
    cnt = Counter(S for S in apply_log if S is not None)
    return {
        "level": measure_class(state, tasks),
        "state_hash": ref.behavior_hash_f(state[0], state[1]),
        "wf_readout": wf_readout(state),
        "apply_n": sum(cnt.values()),
        "apply_inj": cnt[inj_skel] if inj_skel else 0,
        "apply_true": cnt[truth] if truth else 0,
        "apply_top": [[list(S), c] for S, c in cnt.most_common(6)],
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    args = ap.parse_args()

    # C 世界：仅旁路 monkeypatch WORLDS，不碰主线文件
    r.WORLDS["C"] = TRUTH_C
    d7.WORLDS["C"] = TRUTH_C
    d8.WORLDS["C"] = TRUTH_C
    tasks_a, tasks_b = d7._tasks()
    tasks_c = r.gen_tasks("C", C_NTASKS, C_SEED)
    if len(tasks_c) != C_NTASKS:
        raise d7.ApparatusError("C 任务数异常")

    s0_a = (tasks_a[BLOCK[0]]["wrong"], ref.empty_w(), 0)
    st_a_skel, _ = d7.run_steps(tasks_a, A_BLOCK, "A", EVNAME, "PEAKED-A", s0_a, lam=LAM)
    s0_af = (tasks_a[A_BLOCK[0]]["wrong"], d8.empty_wf(), 0)
    st_a_f, _ = d8.run_steps_f(tasks_a, A_BLOCK, "A", EVNAME, "PEAKED-A", s0_af, lam=LAM)

    cells = {}
    # ---- 锚点 ----
    st, log = run_skel(tasks_b, d7.PROPOSERS["PEAKED-A"], "lex", BAD, 16)
    cells["B|skel-inj-none(anchor)"] = skel_cell(tasks_b, st, log, BAD, TRUTH_B)
    cells["B|class-A-native(anchor)"] = {
        "level": measure_class(st_a_f, tasks_b, "PEAKED-A"),
        "state_hash": ref.behavior_hash_f(st_a_f[0], st_a_f[1]),
        "wf_readout": wf_readout(st_a_f),
    }
    print("anchor B inj:", cells["B|skel-inj-none(anchor)"]["level"],
          cells["B|skel-inj-none(anchor)"]["state_hash"][:12], flush=True)
    print("anchor B class:", cells["B|class-A-native(anchor)"]["level"], flush=True)

    # ---- C 骨架级 ----
    s0_c = (tasks_c[BLOCK[0]]["wrong"], ref.empty_w(), 0)
    cells["C|skel-base"] = {
        "level": measure_skel(s0_c, tasks_c),
        "state_hash": ref.behavior_hash(s0_c[0], s0_c[1]),
        "w_readout": w_readout(s0_c),
    }
    cells["C|skel-A-native"] = {
        "level": measure_skel(st_a_skel, tasks_c),
        "state_hash": ref.behavior_hash(st_a_skel[0], st_a_skel[1]),
        "w_readout": w_readout(st_a_skel),
    }
    st, log = run_skel(tasks_c, PROPOSER_C, "lex", None, 0)
    cells["C|peakedC-base"] = skel_cell(tasks_c, st, log, None, None)
    print("C|peakedC-base", cells["C|peakedC-base"]["level"], flush=True)
    for name, rule, inj, truth in (
        ("C|skel-inj-none", "lex", BAD, TRUTH_C),
        ("C|skel-inj-afffirst", "afffirst", BAD, TRUTH_C),
        ("C|skel-rescue", "lex", TRUTH_C, TRUTH_C),
    ):
        st, log = run_skel(tasks_c, d7.PROPOSERS["PEAKED-A"], rule, inj, 16)
        cells[name] = skel_cell(tasks_c, st, log, inj, truth)
        print(name, cells[name]["level"], flush=True)

    # ---- C 类级 ----
    s0_cf = (tasks_c[BLOCK[0]]["wrong"], d8.empty_wf(), 0)
    cells["C|class-base"] = {
        "level": measure_class(s0_cf, tasks_c),
        "state_hash": ref.behavior_hash_f(s0_cf[0], s0_cf[1]),
        "wf_readout": wf_readout(s0_cf),
    }
    cells["C|class-A-native"] = {
        "level": measure_class(st_a_f, tasks_c),
        "state_hash": ref.behavior_hash_f(st_a_f[0], st_a_f[1]),
        "wf_readout": wf_readout(st_a_f),
    }
    wf_or = list(st_a_f[1])
    wf_or[d8.FEATURES.index(d8._feat(TRUTH_C))] += 13
    st_or = (st_a_f[0], tuple(wf_or), st_a_f[2])
    cells["C|class-oracle"] = {
        "level": measure_class(st_or, tasks_c),
        "state_hash": ref.behavior_hash_f(st_or[0], st_or[1]),
        "wf_readout": wf_readout(st_or),
    }
    st, log = run_class(tasks_c, d7.PROPOSERS["PEAKED-A"], "lex", BAD, 16)
    cells["C|class-inj-none"] = class_cell(tasks_c, st, log, BAD, TRUTH_C)
    print("C|class-inj-none", cells["C|class-inj-none"]["level"], flush=True)

    lv = {k: Fraction(v["level"]) for k, v in cells.items()}
    logic = {
        "L0_anchor_inj": cells["B|skel-inj-none(anchor)"]["level"] == B_INJ_ANCHOR[0]
                         and cells["B|skel-inj-none(anchor)"]["state_hash"].startswith(B_INJ_ANCHOR[1]),
        "L0_anchor_class": cells["B|class-A-native(anchor)"]["level"] == B_CLASS_ANCHOR[0],
        "L1_C_collapse": lv["C|skel-inj-none"] < lv["C|skel-base"],
        "L2_C_afffirst_rescue": lv["C|skel-inj-afffirst"] > lv["C|skel-inj-none"],
        "L3_C_afffirst_reaches_base": lv["C|skel-inj-afffirst"] >= lv["C|skel-base"],
        "L4_coincidence_necessary": (lv["C|class-A-native"] - lv["C|class-base"]) < B_CLASS_GAIN_FROZEN,
        "L5_class_oracle_reachable": (lv["C|class-oracle"] > lv["C|class-A-native"]
                                      and lv["C|class-oracle"] > lv["C|class-base"]),
        "L6_no_exceed_rescue": lv["C|skel-rescue"] >= lv["C|skel-inj-afffirst"],
        "L7_C_world_healthy": lv["C|peakedC-base"] >= Fraction(31, 160),
    }
    result = {
        "schema": "sidequest-cworld-v1",
        "note": "旁路：C 世界为旁路构造（异类骨架），非主线出题器/判词；不触碰主线文件。",
        "setup": {
            "truth_A": list(TRUTH_A), "truth_B": list(TRUTH_B), "truth_C": list(TRUTH_C),
            "class_A": list(d8._feat(TRUTH_A)), "class_B": list(d8._feat(TRUTH_B)),
            "class_C": list(d8._feat(TRUTH_C)), "class_BAD": list(d8._feat(BAD)),
            "A_B_BAD_same_class": (d8._feat(TRUTH_A) == d8._feat(TRUTH_B) == d8._feat(BAD)),
            "C_differs_from_A": d8._feat(TRUTH_C) != d8._feat(TRUTH_A),
            "c_seed": C_SEED, "c_tasks": C_NTASKS, "block": [BLOCK[0], BLOCK[-1] + 1],
            "a_native_block": [A_BLOCK[0], A_BLOCK[-1] + 1],
            "holdout": [HOLDOUT[0], HOLDOUT[-1]], "inject_skel": list(BAD), "inject_len": 16,
            "evname": EVNAME, "lambda": LAM, "K": d7.D7_K, "readout": "UNIFORM",
            "b_anchors": {"inj": list(B_INJ_ANCHOR), "class": list(B_CLASS_ANCHOR),
                          "class_gain_frozen": str(B_CLASS_GAIN_FROZEN)},
            "peaked_c_peak": float(PROPOSER_C[TRUTH_C]),
        },
        "cells": cells,
        "query_logic": {k: bool(v) for k, v in logic.items()},
        "trust_root": ref.trust_roots(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WRITTEN", args.out, flush=True)
    print("logic", json.dumps(result["query_logic"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
